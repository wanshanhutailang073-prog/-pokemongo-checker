import streamlit as st
import re, requests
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

def extract_pokemon_info(soup, url):
    name, cond = "", ""
    texts = [soup.find("h1").get_text(strip=True) if soup.find("h1") else "", soup.title.get_text(strip=True) if soup.title else ""]
    for t in texts:
        if "の個体値" in t:
            name = t.split("の個体値")[0].strip()
            break
    if not name:
        sel = soup.find("select", {"id": "id"}) or soup.find("select", {"name": "id"})
        if sel and sel.find("option", selected=True):
            name = sel.find("option", selected=True).get_text(strip=True)
    for h3 in soup.find_all("h3"):
        t = h3.get_text(strip=True)
        if t and "ステータスで絞り込み" not in t and "個体値ランク" not in t:
            cond = t
            break
    qs = parse_qs(urlparse(url).query)
    lg = {"1": "スーパー", "2": "ハイパー", "3": "マスター", "0": "リトル"}.get(qs.get("lg", [""])[0], "")
    if not name:
        name = f"ID:{qs.get('id', ['不明'])[0]}"
    return (f"{name}（{lg}）" if lg else name), cond

def extract_iv(img):
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    card = arr[int(h*0.65):int(h*0.88), int(w*0.08):int(w*0.52)]
    r, g, b = card[:,:,0].astype(int), card[:,:,1].astype(int), card[:,:,2].astype(int)
    gauge = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
    ch, cw = card.shape[:2]
    gx1, gx2 = int(cw*0.08), int(cw*0.88)
    g_area, gw = gauge[:, gx1:gx2], gx2 - gx1
    w_rows = np.where(((r > 235) & (g > 235) & (b > 235)).mean(axis=1) > 0.5)[0]
    if len(w_rows) < 20 or (w_rows[-1] - w_rows[0]) < 50:
        return None
    top_y, card_h = w_rows[0], w_rows[-1] - w_rows[0]
    ivs = []
    for br in [0.31, 0.58, 0.85]:
        yc = int(top_y + card_h * br)
        xs = np.where(g_area[max(0, yc-2):min(ch, yc+3), :].any(axis=0))[0]
        if len(xs) == 0 or xs[0] > gw * 0.15:
            ivs.append(0)
        else:
            ivs.append(max(0, min(15, int(round((xs[-1] / gw) * 15)))))
    return tuple(ivs)

st.markdown("**1. みんポケの条件付きURL**")
c1, c2 = st.columns([5, 1])
with c1:
    url = st.text_input("URL", key="url_input", placeholder="https://9db.jp?...", label_visibility="collapsed")
with c2:
    st.button("✕", on_click=clear_url, use_container_width=True)

if url.startswith("http") and url in st.session_state.best_records:
    rec = st.session_state.best_records[url]
    st.success(f"🏆 【{rec['name']}】保存中ベスト：**{rec['rank']}位**（`{rec['iv']}` / CP {rec['cp']}）")

files = st.file_uploader("2A. スクショ画像（複数OK）", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
raw_ivs = st.text_area("2B. 手打ち入力（改行区切り）", height=90, placeholder="0 5 3\n9 8 14")

if st.button("一括判定する", type="primary", use_container_width=True):
    if not url.startswith("http"):
        st.error("URLを入力してください。")
    elif not files and not raw_ivs.strip():
        st.error("画像か個体値を入力してください。")
    else:
        items = [{"src": f.name, "iv": extract_iv(Image.open(f))} for f in (files or [])]
        for line in raw_ivs.splitlines():
            nums = list(map(int, re.findall(r'\d+', line)))
            if len(nums) >= 3:
                items.append({"src": "手入力", "iv": tuple(nums[:3])})
        with st.spinner("解析中..."):
            try:
                ua = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
                res = requests.get(url, headers={"User-Agent": ua}, timeout=15)
                res.encoding = res.apparent_encoding
                soup = BeautifulSoup(res.text, "html.parser")
                p_name, cond = extract_pokemon_info(soup, url)
                rank_map = {}
                for tr in soup.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                    if len(tds) >= 7 and tds[0].isdigit() and int(tds[0]) <= 200:
                        iv_key = (int(tds[1]), int(tds[2]), int(tds[3]))
                        if iv_key not in rank_map:
                            rank_map[iv_key] = {"r": int(tds[0]), "pl": tds[4], "cp": tds[5]}
                if not rank_map:
                    st.warning("表が読み取れませんでした。URLが正しいか確認してください。")
                else:
                    st.subheader(f"🔍 {p_name}")
                    if cond:
                        st.caption(f"条件：{cond}")
                    prev = st.session_state.best_records.get(url)
                    prev_r = prev["rank"] if prev else 999999
                    cur_best, rows = None, []
                    for it in items:
                        iv = it["iv"]
                        if not iv:
                            rows.append({"判定": "⚠️読取失敗", "元データ": it["src"], "個体値": "-", "順位": "-", "比較": "-", "CP": "-", "PL": "-"})
                        elif iv in rank_map:
                            inf = rank_map[iv]
                            rn, iv_s = inf["r"], f"{iv[0]}/{iv[1]}/{iv[2]}"
                            comp = "👑最高更新!" if rn < prev_r else ("✨同率" if rn == prev_r else (f"ベストより{rn-prev_r}位下" if prev else "基準"))
                            if cur_best is None or rn < cur_best["rank"]:
                                cur_best = {"name": p_name, "condition": cond, "rank": rn, "iv": iv_s, "cp": inf["cp"], "pl": inf["pl"], "url": url}
                            rows.append({"判定": "👑更新" if rn < prev_r else "✅合格", "元データ": it["src"], "個体値": iv_s, "順位": f"{rn}位", "比較": comp, "CP": inf["cp"], "PL": inf["pl"]})
                        else:
                            rows.append({"判定": "❌圏外", "元データ": it["src"], "個体値": f"{iv[0]}/{iv[1]}/{iv[2]}", "順位": "-", "比較": "-", "CP": "-", "PL": "-"})
                    if cur_best and cur_best["rank"] < prev_r:
                        st.session_state.best_records[url] = cur_best
                        st.balloons()
                        st.success(f"🎉 新記録！{cur_best['rank']}位（{cur_best['iv']}）を保存しました！")
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"エラー: {e}")

st.divider()
st.subheader("🏆 保存リスト＆CSVバックアップ")
up_csv = st.file_uploader("📤 CSVから復元", type=["csv"])
if up_csv and st.button("CSVを復元する", use_container_width=True):
    for _, row in pd.read_csv(up_csv).iterrows():
        u, rn = str(row["url"]), int(row["rank"])
        if u not in st.session_state.best_records or rn < st.session_state.best_records[u]["rank"]:
            st.session_state.best_records[u] = {"name": str(row["name"]), "condition": str(row.get("condition", "")), "rank": rn, "iv": str(row["iv"]), "cp": str(row["cp"]), "pl": str(row["pl"]), "url": u}
    st.rerun()

if st.session_state.best_records:
    opts = {f"{v['name']}｜{v['rank']}位 ({v['iv']})": k for k, v in st.session_state.best_records.items()}
    st.dataframe(pd.DataFrame([{"ポケモン": v["name"], "順位": f"{v['rank']}位", "個体値": v["iv"], "CP": v["cp"], "PL": v["pl"]} for v in st.session_state.best_records.values()]), use_container_width=True, hide_index=True)
    csv_data = pd.DataFrame(list(st.session_state.best_records.values())).to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 CSVで保存", csv_data, "pokemongo_iv_backup.csv", "text/csv", use_container_width=True)
    sel = st.selectbox("選択", list(opts.keys()), label_visibility="collapsed")
    b1, b2 = st.columns(2)
    with b1:
        st.button("📋 URLセット", on_click=lambda: st.session_state.update(url_input=opts[sel]), use_container_width=True)
    with b2:
        if st.button("🗑️ 1件削除", use_container_width=True):
            del st.session_state.best_records[opts[sel]]
            st.rerun()
    if st.button("全削除", use_container_width=True):
        st.session_state.best_records = {}
        st.rerun()
