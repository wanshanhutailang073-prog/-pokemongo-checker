import streamlit as st
import re
import requests
from bs4 import BeautifulSoup
import pandas as pd

st.set_page_config(page_title="みんポケ一括個体値チェッカー", layout="centered")

st.title("みんポケ一括個体値チェッカー")
st.caption("みんポケの条件付きURLと手持ちの個体値を1秒で一括照合します。")

url = st.text_input("1. みんポケの条件付きURLを貼り付け", placeholder="https://9db.jp?...")
raw_ivs = st.text_area(
    "2. 手持ちの個体値を改行区切りで一括入力（例: 0 5 3 や 9/8/14）",
    height=180,
    placeholder="0 5 3\n9 8 14\n15 15 15\n4 14 1"
)

if st.button("一括判定する", type="primary", use_container_width=True):
    if not url.startswith("http"):
        st.error("正しいURLを入力してください。")
    elif not raw_ivs.strip():
        st.error("個体値を1つ以上入力してください。")
    else:
        parsed_ivs = []
        for line in raw_ivs.splitlines():
            nums = list(map(int, re.findall(r'\d+', line)))
            if len(nums) >= 3:
                parsed_ivs.append((nums[0], nums[1], nums[2]))

        if not parsed_ivs:
            st.error("個体値を読み取れませんでした。「0 5 3」や「0/5/3」の形式で入力してください。")
        else:
            with st.spinner("みんポケのデータを取得中..."):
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
                        for atk, dfn, hp in parsed_ivs:
                            iv_str = f"{atk} / {dfn} / {hp}"
                            if (atk, dfn, hp) in rank_map:
                                info = rank_map[(atk, dfn, hp)]
                                results.append({
                                    "判定": "✅ 合格",
                                    "個体値": iv_str,
                                    "順位": info["順位"],
                                    "PL": info["PL"],
                                    "CP": info["CP"],
                                    "SCP'": info["SCP'"]
                                })
                            else:
                                results.append({
                                    "判定": "❌ 圏外",
                                    "個体値": iv_str,
                                    "順位": "-",
                                    "PL": "-",
                                    "CP": "-",
                                    "SCP'": "-"
                                })

                        df = pd.DataFrame(results)
                        st.dataframe(df, use_container_width=True, hide_index=True)

                except Exception as e:
                    st.error(f"取得中にエラーが発生しました: {e}")
