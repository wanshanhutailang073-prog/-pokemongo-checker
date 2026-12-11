import streamlit as st
import re
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from PIL import Image
from urllib.parse import urlparse, parse_qs

st.set_page_config(page_title="みんポケ一括個体値チェッカー", layout="centered")

if "best_records" not in st.session_state:
    st.session_state.best_records = {}

st.title("みんポケ一括個体値チェッカー")
st.caption("ポケモン名の自動表示＆一番良かった個体の保存・削除に対応！")

def extract_pokemon_info(soup: BeautifulSoup, url: str):
    pokemon_name = ""
    condition_title = ""

    page_title = soup.title.get_text(strip=True) if soup.title else ""
    h1 = soup.find("h1")
    h1_text = h1.get_text(strip=True) if h1 else ""

    for text in [h1_text, page_title]:
        if "の個体値" in text:
            pokemon_name = text.split("の個体値")[0].strip()
            break
        elif "｜" in text:
            part = text.split("｜")[0].strip()
            if part and "個体値" not in part:
                pokemon_name = part
                break

    if not pokemon_name:
        sel = soup.find("select", {"id": "id"}) or soup.find("select", {"name": "id"})
        if sel:
            opt = sel.find("option", selected=True)
            if opt:
                pokemon_name = opt.get_text(strip=True)

    for h3 in soup.find_all("h3"):
        t = h3.get_text(strip=True)
        if t and "ステータスで絞り込み" not in t and "個体値ランク" not in t:
            condition_title = t
            break
    if not condition_title:
        h3_first = soup.find("h3")
        condition_title = h3_first.get_text(strip=True) if h3_first else ""

    qs = parse_qs(urlparse(url).query)
    lg_map = {"1": "スーパーリーグ", "2": "ハイパーリーグ", "3": "マスターリーグ", "0": "リトルカップ"}
    league_name = lg_map.get(qs.get("lg", [""])[0], "")

    if not pokemon_name:
        pokemon_name = f"ポケモンID:{qs.get('id', ['不明'])[0]}"

    display_header = f"{pokemon_name}（{league_name}）" if league_name else pokemon_name
    return display_header, condition_title

def extract_iv_from_image(img: Image.Image):
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    arr = np.array(img_rgb)

    card = arr[int(h * 0.65):int(h * 0.88), int(w * 0.08):int(w * 0.52)]
    r, g, b = card[:, :, 0].astype(int), card[:, :, 1].astype(int), card[:, :, 2].astype(int)

    is_gauge_color = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
    ch, cw = card.shape[:2]
    gx1, gx2 = int(cw * 0.08), int(cw * 0.88)
    gauge_area = is_gauge_color[:, gx1:gx2]
    g_width = gx2 - gx1

    is_white_card = (r > 235) & (g > 235) & (b > 235)
    white_rows = np.where(is_white_card.mean(axis=1) > 0.5)[0]
    if len(white_rows) < 20:
        return None

    top_y, bot_y = white_rows[0], white_rows[-1]
    card_h = bot_y - top_y
    if card_h < 50:
        return None

    ivs = []
    for br in [0.31, 0.58, 0.85]:
        yc = int(top_y + card_h * br)
        strip = gauge_area[max(0, yc - 2):min(ch, yc + 3), :]
        colored_xs = np.where(strip.any(axis=0))[0]
        if len(colored_xs) == 0 or colored_xs[0] > g_width * 0.15:
            ivs.append(0)
        else:
            val = int(round((colored_xs[-1] / g_width) * 15))
            ivs.append(max(0, min(15, val)))

    return tuple(ivs)

url = st.text_input("1. みんポケの条件付きURLを貼り付け", placeholder="https://9db.jp?...")

if url.startswith("http") and url in st.session_state.best_records:
    rec = st.session_state.best_records[url]
    st.success(f"🏆 【{rec['name']}】保存中の最高順位：**{rec['rank']}位**（個体値 `{rec['iv']}` / CP {rec['cp']} / PL {rec['pl']}）")

uploaded_files = st.file_uploader(
    "2A. 評価画面のスクショをアップロード（複数枚まとめて選択OK）",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

raw_ivs = st.text_area(
    "2B. 手打ちで入力する場合（改行区切り 例: 0 5 3 や 9/8/14）",
    height=120,
    placeholder="0 5 3\n9 8 14"
)

if st.button("一括判定する", type="primary", use_container_width=True):
    if not url.startswith("http"):
        st.error("正しいURLを入力してください。")
    elif not uploaded_files and not raw_ivs.strip():
        st.error("画像をアップロードするか、個体値を入力してください。")
    else:
        items_to_check = []
        if uploaded_files:
            for f in uploaded_files:
                iv = extract_iv_from_image(Image.open(f))
                items_to_check.append({"source": f.name, "iv": iv})
        if raw_ivs.strip():
            for line in raw_ivs.splitlines():
                nums = list(map(int, re.findall(r'\d+', line)))
                if len(nums) >= 3:
                    items_to_check.append({"source": "手入力", "iv": (nums[0], nums[1], nums[2])})

        with st.spinner("みんポケのデータと画像を解析中..."):
            try:
                headers = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"}
                res = requests.get(url, headers=headers, timeout=15)
                res.encoding = res.apparent_encoding
                soup = BeautifulSoup(res.text, "html.parser")

                pokemon_header, condition_title = extract_pokemon_info(soup, url)

                rank_map = {}
                for tr in soup.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                    if len(tds) >= 7 and tds[0].isdigit():
                        rank = int(tds[0])
                        if rank > 200:
                            continue
                        atk, dfn, hp = int(tds[1]), int(tds[2]), int(tds[3])
                        if (atk, dfn, hp) not in rank_map:
                            rank_map[(atk, dfn, hp)] = {
                                "rank_num": rank,
                                "順位": f"{rank}位",
                                "PL": tds[4],
                                "CP": tds[5],
                                "SCP'": tds[6]
                            }

                if not rank_map:
                    st.warning("表データが読み取れませんでした。URLが正しいか確認してください。")
                else:
                    st.subheader(f"🔍 対象：{pokemon_header}")
                    if condition_title:
                        st.caption(f"条件：{condition_title}（上位 {len(rank_map)} 通り取得）")

                    prev_best = st.session_state.best_records.get(url)
                    prev_best_rank = prev_best["rank"] if prev_best else 999999
                    current_best_item = None
                    results = []

                    for item in items_to_check:
                        iv = item["iv"]
                        if iv is None:
                            results.append({"判定": "⚠️ 読取失敗", "元データ": item["source"], "個体値": "-", "順位": "-", "ベスト比較": "-", "CP": "-", "PL": "-"})
                        elif iv in rank_map:
                            info = rank_map[iv]
                            r_num = info["rank_num"]
                            iv_str = f"{iv[0]} / {iv[1]} / {iv[2]}"

                            if r_num < prev_best_rank:
                                comp_str, status_str = "👑 過去最高更新！", "👑 最高更新"
                            elif r_num == prev_best_rank:
                                comp_str, status_str = "✨ 過去最高と同率", "✅ 合格"
                            elif prev_best:
                                comp_str, status_str = f"ベスト({prev_best_rank}位)より {r_num - prev_best_rank}位下", "✅ 合格"
                            else:
                                comp_str, status_str = "今回の基準", "✅ 合格"

                            if current_best_item is None or r_num < current_best_item["rank"]:
                                current_best_item = {
                                    "name": pokemon_header,
                                    "condition": condition_title,
                                    "rank": r_num,
                                    "iv": iv_str,
                                    "cp": info["CP"],
                                    "pl": info["PL"],
                                    "url": url
                                }

                            results.append({"判定": status_str, "元データ": item["source"], "個体値": iv_str, "順位": info["順位"], "ベスト比較": comp_str, "CP": info["CP"], "PL": info["PL"]})
                        else:
                            results.append({"判定": "❌ 圏外", "元データ": item["source"], "個体値": f"{iv[0]} / {iv[1]} / {iv[2]}", "順位": "-", "ベスト比較": f"ベストは {prev_best_rank}位" if prev_best else "-", "CP": "-", "PL": "-"})

                    if current_best_item and current_best_item["rank"] < prev_best_rank:
                        st.session_state.best_records[url] = current_best_item
                        st.balloons()
                        st.success(f"🎉 新記録！一番良かった個体：**{current_best_item['rank']}位**（`{current_best_item['iv']}` / CP {current_best_item['cp']}）を自動保存しました！")
                    elif prev_best:
                        st.info(f"🏆 保存中の最高個体：**{prev_best['rank']}位**（`{prev_best['iv']}` / CP {prev_best['cp']}）")

                    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"取得中にエラーが発生しました: {e}")

st.divider()
st.subheader("🏆 保存済みの最高順位リスト")

if not st.session_state.best_records:
    st.caption("まだ保存された記録はありません。判定を行うと各ポケモンの一番良い個体が自動でここに保存されます。")
else:
    saved_list = []
    options_map = {}
    for u, rec in st.session_state.best_records.items():
        label = f"{rec['name']}｜{rec['rank']}位 ({rec['iv']})"
        options_map[label] = u
        saved_list.append({
            "ポケモン": rec["name"],
            "最高順位": f"{rec['rank']}位",
            "個体値": rec["iv"],
            "CP": rec["cp"],
            "PL": rec["pl"],
            "条件メモ": rec.get("condition", ""),
            "みんポケURL": rec["url"]
        })

    st.dataframe(pd.DataFrame(saved_list), use_container_width=True, hide_index=True)

    col_del1, col_del2 = st.columns([3, 1])
    with col_del1:
        selected_to_del = st.selectbox("削除する記録を選択", list(options_map.keys()), label_visibility="collapsed")
    with col_del2:
        if st.button("選択を削除", use_container_width=True):
