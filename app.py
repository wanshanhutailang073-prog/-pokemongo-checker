import streamlit as st
import os
import re
import subprocess
import pandas as pd
from playwright.sync_api import sync_playwright

st.set_page_config(page_title="みんポケ一括個体値チェッカー", layout="centered")

@st.cache_resource
def install_browser():
    subprocess.run(["playwright", "install", "chromium"], check=False)

install_browser()

st.title("みんポケ一括個体値チェッカー")
st.caption("みんポケの条件付きURL（上位200位まで）と手持ちの個体値を一気に照合します。")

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
            with st.spinner("みんポケの上位200位データを高速取得中..."):
                try:
                    rank_map = {}
                    title_text = ""
                    with sync_playwright() as p:
                        browser = p.chromium.launch(
                            headless=True,
                            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"]
                        )
                        context = browser.new_context(
                            user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
                        )
                        page = context.new_page()

                        # 画像・フォント・動画・広告などの重い通信をブロックして高速化
                        page.route("**/*", lambda route: route.abort() if route.request.resource_type in ["image", "media", "font"] else route.continue_())

                        page.goto(url, timeout=90000, wait_until="domcontentloaded")
                        page.wait_for_selector("table tr td", timeout=60000)
                        page.wait_for_timeout(1500)

                        h3 = page.locator("h3").first
                        if h3.count() > 0:
                            title_text = h3.inner_text()

                        # 「もっと見る」を1回だけ押して200位まで取得する
                        more_btn = page.locator("text=もっと見る").first
                        if more_btn.is_visible():
                            more_btn.click()
                            page.wait_for_timeout(1000)

                        rows = page.locator("table tr").all()
                        for r in rows:
                            cells = [c.inner_text().strip() for c in r.locator("td").all()]
                            if len(cells) >= 7 and cells[0].isdigit():
                                rank = int(cells[0])
                                if rank > 200:
                                    continue
                                atk, dfn, hp = int(cells[1]), int(cells[2]), int(cells[3])
                                pl, cp, scp = cells[4], cells[5], cells[6]
                                if (atk, dfn, hp) not in rank_map:
                                    rank_map[(atk, dfn, hp)] = {
                                        "順位": f"{rank}位",
                                        "PL": pl,
                                        "CP": cp,
                                        "SCP'": scp
                                    }
                        browser.close()

                    if title_text:
                        st.subheader(title_text)
                    st.info(f"条件一致データ（上位200位以内）：{len(rank_map)} 通り取得完了")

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
                                "判定": "❌ 200位圏外",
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
