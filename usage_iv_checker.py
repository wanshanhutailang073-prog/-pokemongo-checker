import math
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="採用率上位＆厳選ラインチェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.2rem;
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# リーグ別の採用率サンプルデータ（必要に応じて最新ランキングに更新可能）
USAGE_DATA = {
    "スーパーリーグ（CP1500）": {
        "lg": "1",
        "cap": 1500,
        "rankings": [
            {"rank": 1, "name": "ウッウ", "rate": "18.1%"},
            {"rank": 2, "name": "ピクシー", "rate": "15.7%"},
            {"rank": 3, "name": "メルメタル", "rate": "13.8%"},
            {"rank": 4, "name": "ミミロップ", "rate": "11.9%"},
            {"rank": 5, "name": "ヌオー", "rate": "11.4%"},
            {"rank": 6, "name": "ガラガラ", "rate": "10.1%"},
            {"rank": 7, "name": "ノコッチ", "rate": "10.0%"},
            {"rank": 8, "name": "チルタリス", "rate": "9.6%"},
            {"rank": 9, "name": "デンヂムシ", "rate": "9.2%"},
            {"rank": 10, "name": "キュウコン", "rate": "8.8%"},
            {"rank": 11, "name": "ミミッキュ", "rate": "8.5%"},
            {"rank": 12, "name": "ドヒドイデ", "rate": "6.4%"},
            {"rank": 13, "name": "サザンドラ", "rate": "6.4%"},
            {"rank": 14, "name": "ドオー", "rate": "6.1%"},
            {"rank": 15, "name": "ブルンゲル", "rate": "5.8%"},
            {"rank": 16, "name": "ヤミラミ", "rate": "5.5%"},
            {"rank": 17, "name": "カメックス", "rate": "5.4%"},
            {"rank": 18, "name": "マリルリ", "rate": "5.1%"},
            {"rank": 19, "name": "デカヌチャン", "rate": "5.1%"},
            {"rank": 20, "name": "ホルード", "rate": "4.7%"},
        ],
    },
    "ハイパーリーグ（CP2500）": {
        "lg": "2",
        "cap": 2500,
        "rankings": [
            {"rank": 1, "name": "コノヨザル", "rate": "上位"},
            {"rank": 2, "name": "ラウドボーン", "rate": "上位"},
            {"rank": 3, "name": "オーダイル", "rate": "上位"},
            {"rank": 4, "name": "クレベース", "rate": "上位"},
            {"rank": 5, "name": "ギラティナ", "rate": "上位"},
            {"rank": 6, "name": "アーマーガア", "rate": "上位"},
            {"rank": 7, "name": "ヌオー", "rate": "上位"},
            {"rank": 8, "name": "ドオー", "rate": "上位"},
            {"rank": 9, "name": "ピクシー", "rate": "上位"},
            {"rank": 10, "name": "エンペルト", "rate": "上位"},
        ],
    },
    "マスターリーグ（CP無制限）": {
        "lg": "3",
        "cap": None,
        "rankings": [
            {"rank": 1, "name": "ディアルガ", "rate": "上位"},
            {"rank": 2, "name": "パルキア", "rate": "上位"},
            {"rank": 3, "name": "ザシアン", "rate": "上位"},
            {"rank": 4, "name": "ホウオウ", "rate": "上位"},
            {"rank": 5, "name": "キュレム", "rate": "上位"},
            {"rank": 6, "name": "ランドロス", "rate": "上位"},
            {"rank": 7, "name": "ルギア", "rate": "上位"},
            {"rank": 8, "name": "ドリュウズ", "rate": "上位"},
            {"rank": 9, "name": "カイオーガ", "rate": "上位"},
            {"rank": 10, "name": "メタグロス", "rate": "上位"},
        ],
    },
}

CPM = {
    1: 0.094,
    5: 0.27358,
    10: 0.4225,
    15: 0.51739,
    20: 0.5974,
    25: 0.66793,
    30: 0.7317,
    35: 0.76156,
    40: 0.7903,
    45: 0.8153,
    50: 0.8403,
    55: 0.8653,
}


def get_cpm(pl):
  if pl in CPM:
    return CPM[pl]
  ks = sorted(CPM.keys())
  for i in range(len(ks) - 1):
    if ks[i] <= pl <= ks[i + 1]:
      p1, p2, c1, c2 = ks[i], ks[i + 1], CPM[ks[i]], CPM[ks[i + 1]]
      return math.sqrt(c1 * c1 + (c2 * c2 - c1 * c1) * (pl - p1) / (p2 - p1))
  return 0.7903


def calc_cp(ba, bd, bh, ia, id_, ih, pl):
  return max(
      10,
      int(
          math.floor(
              (ba + ia)
              * math.sqrt(bd + id_)
              * math.sqrt(bh + ih)
              * (get_cpm(pl) ** 2)
              / 10
          )
      ),
  )


def parse_pl(pl_val):
  m = re.search(r"\d+(?:\.\d+)?", str(pl_val))
  return float(m.group()) if m else None


def parse_int(val):
  m = re.search(r"\d+", str(val))
  return int(m.group()) if m else None


@st.cache_data(ttl=86400)
def get_db():
  try:
    sr = requests.get(
        "https://pogoapi.net/api/v1/pokemon_stats.json", timeout=10
    ).json()
    er = requests.get(
        "https://pogoapi.net/api/v1/pokemon_evolutions.json", timeout=10
    ).json()
    gh = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species_names.csv"
    jt = requests.get(gh, timeout=10).text

    st_m = {
        x["pokemon_name"]: (
            x["base_attack"],
            x["base_defense"],
            x["base_stamina"],
        )
        for x in sr
        if x.get("form") == "Normal"
    }
    pr_m = {
        ev["pokemon_name"]: it["pokemon_name"]
        for it in er
        for ev in it.get("evolutions", [])
        if ev.get("pokemon_name")
    }
    em, jm = {}, {}
    for l in jt.splitlines()[1:]:
      p = l.split(",")
      if len(p) >= 3:
        if p[1] == "9":
          em[p[0]] = p[2]
        elif p[1] == "11":
          jm[p[2]] = p[0]
    return (
        st_m,
        pr_m,
        jm,
        em,
        {em[s]: j for j, s in jm.items() if s in em},
    )
  except Exception:
    return {}, {}, {}, {}, {}


def find_stats(jp_name):
  cl = re.sub(
      r"^(メガ|シャドウ|ライト|アローラ|ガラル|ヒスイ|パルデア)",
      "",
      jp_name,
  ).strip()
  st_m, pr_m, jm, em, e2j = get_db()
  en = em.get(jm.get(cl, ""))
  if not en:
    return None, "", None
  post_st = st_m.get(en)
  base_en = en
  visited = set()
  while base_en in pr_m and pr_m[base_en] in st_m and base_en not in visited:
    visited.add(base_en)
    base_en = pr_m[base_en]
  pre_n = e2j.get(base_en, cl) if base_en in st_m else ""
  pre_st = st_m.get(base_en)
  return post_st, pre_n, pre_st


@st.cache_data(ttl=3600)
def fetch_9db_top_ranks(poke_name, lg_code, max_pl):
  """9db.jp の検索・ランク表から上位個体値とPL/CPを取得する"""
  ua = (
      "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
      " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
      " Safari/604.1"
  )
  # 9db.jp の個体値ランク検索ページに名前・リーグ・最大PLを渡す
  params = {"lg": lg_code, "maxpl": str(max_pl)}
  search_url = "https://9db.jp/pokego/data/4357?" + urlencode(params)
  try:
    resp = requests.get(search_url, headers={"User-Agent": ua}, timeout=15)
    soup = BeautifulSoup(resp.content, "html.parser")
  except Exception:
    return []

  results = []
  for tr in soup.find_all("tr"):
    tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
    if len(tds) >= 6:
      r_num = parse_int(tds[0])
      if (
          r_num
          and r_num <= 10
          and tds[1].isdigit()
          and tds[2].isdigit()
          and tds[3].isdigit()
      ):
        results.append({
            "順位": f"{r_num}位",
            "個体値": f"{tds[1]}/{tds[2]}/{tds[3]}",
            "PL": tds[4],
            "CP": tds[5],
        })
  return results


def calc_top_pvp_candidates(post_st, cap, max_pl, top_n=10):
  """種族値とCP上限からPvP理想個体（最大ステータス積）の上位を算出する"""
  if not post_st:
    return []
  ba, bd, bh = post_st
  scored = []
  for ia in range(16):
    for id_ in range(16):
      for ih in range(16):
        best_pl = None
        best_cp = None
        best_stat_prod = -1.0
        p = 1.0
        while p <= max_pl:
          cp = calc_cp(ba, bd, bh, ia, id_, ih, p)
          if cap is None or cp <= cap:
            cpm = get_cpm(p)
            stat_prod = ((ba + ia) * cpm) * ((bd + id_) * cpm) * ((bh + ih) * cpm)
            if stat_prod > best_stat_prod:
              best_stat_prod = stat_prod
              best_pl = p
              best_cp = cp
          else:
            break
          p = round(p + 0.5, 1)
        if best_pl is not None:
          scored.append({
              "stat_prod": best_stat_prod,
              "atk": ia,
              "def": id_,
              "hp": ih,
              "pl": best_pl,
              "cp": best_cp,
          })

  scored.sort(key=lambda x: x["stat_prod"], reverse=True)
  if not scored:
    return []
  top_prod = scored[0]["stat_prod"]
  rows = []
  for idx, item in enumerate(scored[:top_n], start=1):
    pct = (item["stat_prod"] / top_prod) * 100 if top_prod > 0 else 100.0
    rows.append({
        "理想順": f"{idx}位",
        "個体値": f"{item['atk']}/{item['def']}/{item['hp']}",
        "PL": item["pl"],
        "CP": item["cp"],
        "理想比": f"{pct:.2f}%",
    })
  return rows


st.subheader("採用率上位＆厳選ラインチェッカー")

league_name = st.selectbox("リーグを選択", list(USAGE_DATA.keys()))
league_info = USAGE_DATA[league_name]
max_items = len(league_info["rankings"])
top_k = st.slider(
    "採用率の上位何匹まで表示？",
    min_value=3,
    max_value=max_items,
    value=min(10, max_items),
)
max_pl = st.select_slider(
    "最大PL", options=[40.0, 50.0, 51.0], value=50.0
)

top_list = league_info["rankings"][:top_k]
poke_options = [f"{x['rank']}位：{x['name']}（採用率 {x['rate']}）" for x in top_list]

st.markdown("**採用率ランキング上位**")
st.dataframe(
    pd.DataFrame([
        {
            "採用順": f"{x['rank']}位",
            "ポケモン": x["name"],
            "採用率": x["rate"],
        }
        for x in top_list
    ]),
    use_container_width=True,
    hide_index=True,
)

selected_label = st.selectbox("厳選ラインを調べたいポケモンを選択", poke_options)
selected_poke = top_list[poke_options.index(selected_label)]["name"]

if st.button("厳選ラインを調べる", type="primary", use_container_width=True):
  with st.spinner(f"{selected_poke} の厳選ラインを計算中..."):
    post_st, pre_n, pre_st = find_stats(selected_poke)
    cap = league_info["cap"]

    st.markdown(f"### 🎯 {selected_poke}（{league_name}）")

    if not post_st:
      st.warning(
          "種族値データを取得できませんでした。フォルム表記（例：ガラルのすがた等）や通信状況を確認してください。"
      )
    else:
      # 進化前CP上限の目安を表示
      if cap and pre_st:
        candidates = calc_top_pvp_candidates(post_st, cap, max_pl, top_n=20)
        pre_cps = [calc_cp(*pre_st, c["個体値"].split("/")[0] if False else int(c["個体値"].split("/")[0]), int(c["個体値"].split("/")[1]), int(c["個体値"].split("/")[2]), c["PL"]) for c in candidates]
        if pre_cps:
          st.info(
              f"💡 **進化前（{pre_n}）の厳選目安**：上位個体ラインでは **CP {min(pre_cps)}〜{max(pre_cps)}** 付近が目安（検索用：`{pre_n}&cp-{max(pre_cps)}`）"
          )

      st.markdown("**理想個体（ステータス積ベース）TOP10**")
      top_rows = calc_top_pvp_candidates(post_st, cap, max_pl, top_n=10)
      if top_rows:
        # 進化前CPも添える
        enriched = []
        for r in top_rows:
          ia, id_, ih = map(int, r["個体値"].split("/"))
          row_obj = dict(r)
          if pre_st:
            row_obj["進化前CP"] = calc_cp(*pre_st, ia, id_, ih, r["PL"])
          enriched.append(row_obj)
        st.dataframe(
            pd.DataFrame(enriched), use_container_width=True, hide_index=True
        )
      else:
        st.warning("該当リーグのCP上限内で育成可能な個体が見つかりませんでした。")
