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
    """評価画面の白いカード領域を基準に、3本のゲージ(0〜15)を正確に計測する"""
    img_rgb = img.convert("RGB")
    w, h = img_rgb.size
    arr = np.array(img_rgb)

    # 1. 画面左下にある白い評価カードの領域を検出
    # 評価カードは画面幅の約8%〜52%、高さの約65%〜88%付近にある
    card_x1, card_x2 = int(w * 0.08), int(w * 0.52)
    card_y1, card_y2 = int(h * 0.65), int(h * 0.88)
    card = arr[card_y1:card_y2, card_x1:card_x2]

    r = card[:, :, 0].astype(int)
    g = card[:, :, 1].astype(int)
    b = card[:, :, 2].astype(int)

    # 2. ゲージの色（通常時のオレンジ、MAX時のピンク赤）だけを抽出
    # 白背景(R,G,Bすべて高い)やグレー枠(R,G,Bが近い)を厳密に除外
    is_gauge_color = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)

    # 3. 縦方向（Y軸）にスキャンして、ゲージの帯が存在するY座標を特定
    row_hits = is_gauge_color.sum(axis=1)
    # ゲージの太さ分（数ピクセル）だけ色がある行を抽出（文字行は幅が広すぎる・分散する）
    ch, cw = card.shape[:2]

    # ゲージはカード内のX=8%〜88%の位置に収まる
    gx1, gx2 = int(cw * 0.08), int(cw * 0.88)
    gauge_area = is_gauge_color[:, gx1:gx2]
    g_width = gx2 - gx1

    # 3本のバーはカード内でほぼ等間隔に並んでいる
    # カードの上端・下端（白い四角の境界）を検出して相対位置を確定
    is_white_card = (r > 235) & (g > 235) & (b > 235)
    white_rows = np.where(is_white_card.mean(axis=1) > 0.5)[0]

    if len(white_rows) < 20:
        return None

    top_y = white_rows[0]
    bot_y = white_rows[-1]
    card_h = bot_y - top_y

    if card_h < 50:
        return None

    # 白い評価カードの上端からの相対比率で3本のゲージ中心Yを算出
    # 攻撃: 約31%, 防御: 約58%, HP: 約85%
    bar_ratios = [0.31, 0.58, 0.85]

    ivs = []
    for br in bar_ratios:
        yc = int(top_y + card_h * br)
        # ゲージの芯（上下2px）のピクセルを取得
        strip = gauge_area[max(0, yc - 2):min(ch, yc + 3), :]
        colored_xs = np.where(strip.any(axis=0))[0]

        if len(colored_xs) == 0:
            ivs.append(0)
        else:
            # 左端（0の位置）から右端までの距離を計測
            # 最初の着色ピクセルが左端付近にあることを確認
            if colored_xs[0] > g_width * 0.15:
                ivs.append(0)
            else:
                filled_len = colored_xs[-1]
                val = int(round((filled_len / g_width) * 15))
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

        if uploaded_files:
            for f in uploaded_files:
                img = Image.open(f)
                iv = extract_iv_from_image(img)
                if iv is not None:
                    items_to_check.append({"source": f.name, "iv": iv})
                else:
                    items_to_check.append({"source": f.name, "iv": None})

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
