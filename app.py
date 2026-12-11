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
if "url_input" not in st.session_state:
    st.session_state.url_input = ""

def clear_url():
    st.session_state.url_input = ""

st.title("みんポケ一括個体値チェッカー")
st.caption("ワンタップでURL消去＆保存済みURLの呼び出し・ベスト個体比較に対応！")

def extract_pokemon_info(soup: BeautifulSoup, url: str):
    pokemon_name, condition_title = "", ""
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
        if sel and sel.find("option", selected=True):
            pokemon_name = sel.find("option", selected=True).get_text(strip=True)

    for h3 in soup.find_all("h3"):
        t = h3.get_text(strip=True)
        if t and "ステータスで絞り込み" not in t and "個体値ランク" not in t:
            condition_title = t
            break

    qs = parse_qs(urlparse(url).query)
    lg_map = {"1": "スーパーリーグ", "2": "ハイパーリーグ", "3": "マスターリーグ", "0": "リトルカップ"}
    league_name = lg_map.get(qs.get("lg", [""])[0], "")
    if not pokemon_name:
        pokemon_name = f"ポケモンID:{qs.get('id', ['不明'])[0]}"

    header = f"{pokemon_name}（{league_name}）" if league_name else pokemon_name
    return header, condition_title

def extract_iv_from_image(img: Image.Image):
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    arr = np.array(img_rgb)
    card = arr[int(h * 0.65):int(h * 0.88), int(w * 0.08):int(w * 0.52)]
    r, g, b = card[:, :, 0].astype(int), card[:, :, 1].astype(int), card[:, :, 2].astype(int)

    is_gauge = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
    ch, cw = card.shape[:2]
    gx1, gx2 = int(cw * 0.08), int(cw * 0.88)
    gauge_area = is_gauge[:, gx1:gx2]
    g_width = gx2 - gx1

    is_white = (r > 235) & (g > 235) & (b > 235)
    white_rows = np.where(is_white.mean(axis=1) > 0.5)[0]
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
        xs = np.where(strip.any(axis=0))[0]
        if len(xs) == 0 or xs[0] > g_width * 0.15:
            ivs.append(0)
        else:
            val = int(round((xs[-1] / g_width) * 15))
            ivs.append(max(0, min(15, val)))
    return tuple(ivs)

st.markdown("**1. みんポケの条件付きURLを貼り付け**")
u_col1, u_col2 = st.columns([5, 1])
with u_col1:
    url = st.text_input("URL入力", key="url_input", placeholder="https://9db.jp?...", label_visibility="collapsed")
with u_col2:
    st.button("✕", on_click=clear_url, use_container_width=True, help="URLをワンタップで消去")

if url.startswith("http") and url in st.session_state.best_records:
    rec = st.session_state.best_records[url]
    st.success(f"🏆 【{rec['name']}】保存中の最高順位：**{rec['rank']}位**（個体値 `{rec['iv']}` / CP {rec['cp']} / PL {rec['pl']}）")

uploaded_files = st.file_uploader("2A. 評価画面のスクショをアップロード（複数枚OK）", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
raw_ivs = st.text_area("2B. 手打ちで入力する場合（改行区切り 例: 0 5 3 や 9/8/14）", height=110, placeholder="0 5 3\n9 8 14")

if st.button("一括判定する", type="primary", use_container_width=True):
    if not url.startswith("http"):
        st.error("正しいURLを入力してください。")
    elif not uploaded_files and not raw_ivs.strip():
        st.error("画像をアップロードするか、個体値を入力してください。")
    else:
        items_to_check = []
        if uploaded_files:
            for f in uploaded_files:
                items_to_check.append({"source": f.name, "iv": extract_iv_from_image(Image.open(f))})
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
                            rank_map[(atk, dfn, hp)] = {"rank_num": rank, "順位": f"{rank}位", "PL": tds[4], "CP": tds[5]}

                if not rank_map:
                    st.warning("表データが読み取れませんでした。URLが正しいか確認してください。")
                else:
                    st.subheader(f"🔍 対象：{pokemon_header}")
                    if condition_title:
                        st.caption(f"条件：{condition_title}（上位 {len(rank_map)} 通り取得）")

                    prev_best = st.session_state.best_records.get(url)
                    prev_best_rank = prev_best["rank"] if prev_best else 999999
                    current_best = None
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

                            if current_best is None or r_num < current_best["rank"]:
                                current_best = {"name": pokemon_header, "condition": condition_title, "rank": r_num, "iv": iv_str, "cp": info["CP"], "pl": info["PL"], "url": url}

                            results.append({"判定": status_str, "元データ": item["source"], "個体値": iv_str, "順位": info["順位"], "ベスト比較": comp_str, "CP": info["CP"], "PL": info["PL"]})
                        else:
                            results.append({"判定": "❌ 圏外", "元データ": item["source"], "個体値": f"{iv[0]} / {iv[1]} / {iv[2]}", "順位": "-", "ベスト比較": f"ベストは {prev_best_rank}位" if prev_best else "-", "CP": "-", "PL": "-"})

                    if current_best and current_best["rank"] < prev_best_rank:
                        st.session_state.best_records[url] = current_best
                        st.balloons()
                        st.success(f"🎉 新記録！一番良かった個体：**{current_best['rank']}位**（`{current_best['iv']}` / CP {current_best['cp']}）を自動保存しました！")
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
    saved_list, options_map = [], {}
    for u, rec in st.session_state.best_records.items():
        label = f"{rec['name']}｜{rec['rank']}位 ({rec['iv']})"
        options_map[label] = u
        saved_list.append({"ポケモン": rec["name"], "最高順位": f"{rec['rank']}位", "個体値": rec["iv"], "CP": rec["cp"], "PL": rec["pl"], "みんポケURL": rec["url"]})

    st.dataframe(pd.DataFrame(saved_list), use_container_width=True, hide_index=True)

    selected_label = st.selectbox("操作する記録を選択", list(options_map.keys()), label_visibility="collapsed")
    c1, c2 = st.columns(2)
    with c1:
        def load_selected_url():
            st.session_state.url_input = options_map[selected_label]
        st.button("📋 このURLを上にセット", on_click=load_selected_url, use_container_width=True)
    with c2:
        if st.button("🗑️ この記録を削除", use_container_width=True):
            del st.session_state.best_records[options_map[selected_label]]
            st.rerun()

    if st.button("保存リストをすべて削除", use_container_width=True):
        st.session_state.best_records = {}
        st.rerun()
