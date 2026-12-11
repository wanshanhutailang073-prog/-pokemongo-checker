import streamlit as st
import re
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from PIL import Image

st.set_page_config(page_title="みんポケ一括個体値チェッカー", layout="centered")

st.title("みんポケ一括個体値チェッカー")
st.caption("みんポケの条件付きURLと、スクショ画像（複数枚OK）または手打ち個体値を一括照合します。")

def extract_iv_from_image(img: Image.Image):
    """評価画面のスクリーンショットから攻撃・防御・HPの個体値(0〜15)を推定する"""
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    arr = np.array(img_rgb)

    # 評価バーのオレンジ〜赤色（MAX時のピンク赤も含む）のピクセルを検出
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    is_orange = (r > 200) & (g > 110) & (g < 195) & (b < 80)
    is_pink = (r > 210) & (g > 80) & (g < 150) & (b > 95) & (b < 165)
    bar_mask = is_orange | is_pink

    # バーが存在するX範囲（画面左側の評価枠内）を制限
    x_min, x_max = int(w * 0.08), int(w * 0.55)
    sub_mask = bar_mask[:, x_min:x_max]

    # 各行（Y座標）でバーの色が一定幅以上続いている行を抽出
    row_counts = sub_mask.sum(axis=1)
    active_rows = np.where(row_counts > (w * 0.02))[0]

    if len(active_rows) < 6:
        return None

    # 連続するY座標の塊（攻撃・防御・HPの3本のバー）に分割
    groups = []
    current_group = [active_rows[0]]
    for y in active_rows[1:]:
        if y <= current_group[-1] + 5:
            current_group.append(y)
        else:
            if len(current_group) >= 3:
                groups.append(current_group)
            current_group = [y]
    if len(current_group) >= 3:
        groups.append(current_group)

    # 画面下半分にある3本のバー（攻撃・防御・HP）を取得
    lower_groups = [g for g in groups if np.mean(g) > h * 0.50]
    if len(lower_groups) < 3:
        return None
    target_bars = lower_groups[-3:]

    # ゲージの左端基準と、MAX（15）時の幅を推定
    bar_lefts = []
    bar_rights = []
    for g in target_bars:
        y_mid = int(np.mean(g))
        xs = np.where(sub_mask[y_mid, :])[0]
        if len(xs) > 0:
            bar_lefts.append(xs[0])
            bar_rights.append(xs[-1])

    if len(bar_lefts) < 3:
        return None

    left_edge = min(bar_lefts)
    # 評価バーの全長は画面幅の約34.5%（iPhone標準比率）
    full_width = w * 0.345

    ivs = []
    for right in bar_rights:
        filled = max(0, right - left_edge)
        val = int(round((filled / full_width) * 15))
        val = max(0, min(15, val))
        ivs.append(val)

    return tuple(ivs)

url = st.text_input("1. みんポケの条件付きURLを貼り付け", placeholder="https://9db.jp?...")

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

        # 画像からの読み取り
        if uploaded_files:
            for f in uploaded_files:
                img = Image.open(f)
                iv = extract_iv_from_image(img)
                if iv:
                    items_to_check.append({"source": f.name, "iv": iv})
                else:
                    items_to_check.append({"source": f.name, "iv": None})

        # テキストからの読み取り
        if raw_ivs.strip():
            for line in raw_ivs.splitlines():
                nums = list(map(int, re.findall(r'\d+', line)))
                if len(nums) >= 3:
                    items_to_check.append({"source": "手入力", "iv": (nums[0], nums[1], nums[2])})

        with st.spinner("みんポケのデータと画像を解析中..."):
            try:
                headers = {
                    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
                }
                res = requests.get(url, headers=headers, timeout=15)
                res.encoding = res.apparent_encoding
                soup = BeautifulSoup(res.text, "html.parser")

                h3 = soup.find("h3")
                title_text = h3.get_text(strip=True) if h3 else ""

                rank_map = {}
                for tr in soup.find_all("tr"):
                    tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                    if len(tds) >= 7 and tds[0].isdigit():
                        rank = int(tds[0])
                        if rank > 200:
                            continue
                        atk, dfn, hp = int(tds[1]), int(tds[2]), int(tds[3])
                        pl, cp, scp = tds[4], tds[5], tds[6]
                        if (atk, dfn, hp) not in rank_map:
                            rank_map[(atk, dfn, hp)] = {
                                "順位": f"{rank}位",
                                "PL": pl,
                                "CP": cp,
                                "SCP'": scp
                            }

                if not rank_map:
                    st.warning("表データが読み取れませんでした。URLが正しいか確認してください。")
                else:
                    if title_text:
                        st.subheader(title_text)
                    st.info(f"条件一致データ：{len(rank_map)} 通り取得完了")

                    results = []
                    for item in items_to_check:
                        iv = item["iv"]
                        if iv is None:
                            results.append({
                                "判定": "⚠️ 読取失敗",
                                "元データ": item["source"],
                                "読み取り個体値": "-",
                                "順位": "-",
                                "PL": "-",
                                "CP": "-",
                                "SCP'": "-"
                            })
                        elif iv in rank_map:
                            info = rank_map[iv]
                            results.append({
                                "判定": "✅ 合格",
                                "元データ": item["source"],
                                "読み取り個体値": f"{iv[0]} / {iv[1]} / {iv[2]}",
                                "順位": info["順位"],
                                "PL": info["PL"],
                                "CP": info["CP"],
                                "SCP'": info["SCP'"]
                            })
                        else:
                            results.append({
                                "判定": "❌ 圏外",
                                "元データ": item["source"],
                                "読み取り個体値": f"{iv[0]} / {iv[1]} / {iv[2]}",
                                "順位": "-",
                                "PL": "-",
                                "CP": "-",
                                "SCP'": "-"
                            })

                    df = pd.DataFrame(results)
                    st.dataframe(df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"取得中にエラーが発生しました: {e}")
