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
    """iPhone評価画面のスクリーンショットから攻撃・防御・HPの個体値(0〜15)を精密計測する"""
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    arr = np.array(img_rgb)

    # お使いのiPhone実機データから算出した正確なゲージ座標比率
    left_x = int(w * 0.1158)
    right_x = int(w * 0.4528)
    full_width = right_x - left_x

    # こうげき・ぼうぎょ・HPの各ゲージ中心Y座標比率
    y_ratios = [0.742, 0.794, 0.846]

    ivs = []
    for yr in y_ratios:
        yc = int(h * yr)
        # 上下数ピクセルの範囲（帯状）を切り出して判定
        band = arr[max(0, yc - 4):min(h, yc + 5), left_x:right_x + 5]
        r = band[:, :, 0].astype(int)
        g = band[:, :, 1].astype(int)
        b = band[:, :, 2].astype(int)

        # 通常時のオレンジ色、およびMAX(15)時のピンク赤色を検出
        is_orange = (r > 200) & (g > 110) & (g < 195) & (b < 80)
        is_pink = (r > 210) & (g > 80) & (g < 150) & (b > 95) & (b < 165)
        mask = is_orange | is_pink

        # いずれかの行で色がついているX座標（左端からの距離）を取得
        colored_xs = np.where(mask.any(axis=0))[0]

        if len(colored_xs) == 0:
            # ゲージに色が全くない場合は個体値0
            ivs.append(0)
        else:
            max_x = colored_xs[-1]
            # 1目盛りあたりの幅で割り、四捨五入して0〜15を算出
            val = int(round((max_x / full_width) * 15))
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
                if iv is not None:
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
