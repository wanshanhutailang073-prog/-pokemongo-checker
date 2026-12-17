import math
import re
from urllib.parse import urlencode

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="個体値一括チェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        padding-left: 0.6rem;
        padding-right: 0.6rem;
        max-width: 560px;
    }
    .iv-badge {
        display: inline-block;
        background: #eef2ff;
        color: #1e3a8a;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.6rem;
    }
    .circle-row {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 6px;
        align-items: center;
        margin-top: 4px;
        margin-bottom: 10px;
    }
    .circle-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 30px;
        height: 30px;
        border-radius: 50%;
        font-size: 0.85rem;
        font-weight: 700;
        border: 1.5px solid #94a3b8;
        background: #ffffff;
        color: #1e293b;
        writing-mode: horizontal-tb;
    }
    .circle-num.active {
        background: #2563eb;
        border-color: #2563eb;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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


def extract_iv(img):
  arr = np.array(img.convert("RGB"))
  h, w = arr.shape[:2]
  card = arr[int(h * 0.62) : int(h * 0.88), int(w * 0.04) : int(w * 0.56)]
  if card.size == 0:
    return None
  r = card[:, :, 0].astype(int)
  g = card[:, :, 1].astype(int)
  b = card[:, :, 2].astype(int)

  gauge = (r > 195) & ((r - b) > 55) & (g > 65) & (g < 200)
  ch, cw = card.shape[:2]
  gx1, gx2 = int(cw * 0.05), int(cw * 0.92)
  if gx2 <= gx1:
    return None
  g_area = gauge[:, gx1:gx2]
  gw = gx2 - gx1

  w_rows = np.where(((r > 220) & (g > 220) & (b > 220)).mean(axis=1) > 0.45)[0]
  if len(w_rows) >= 20 and (w_rows[-1] - w_rows[0]) >= 40:
    top_y, card_h = int(w_rows[0]), int(w_rows[-1] - w_rows[0])
  else:
    top_y, card_h = 0, ch

  ivs = []
  for br in [0.31, 0.58, 0.85]:
    yc = int(top_y + card_h * br)
    band = g_area[max(0, yc - 3) : min(ch, yc + 4), :]
    xs = np.where(band.any(axis=0))[0] if band.size else np.array([])
    if len(xs) == 0:
      ivs.append(0)
    else:
      val = int(round((xs[-1] / max(1, gw - 1)) * 15))
      ivs.append(max(0, min(15, val)))
  return tuple(ivs)


@st.cache_data(ttl=3600)
def fetch_9db_top_ranks(poke_name, lg_code, max_pl):
  ua = (
      "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
      " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
      " Safari/604.1"
  )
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


def render_iv_selector(label, state_key, default_val=15):
  if state_key not in st.session_state:
    st.session_state[state_key] = default_val
  cur = st.session_state[state_key]

  st.markdown(f"**{label}：{cur}**")
  circles_html = "".join(
      f'<span class="circle-num{" active" if n == cur else ""}">{n}</span>'
      for n in range(16)
  )
  st.markdown(f'<div class="circle-row">{circles_html}</div>', unsafe_allow_html=True)

  selected_val = st.selectbox(
      f"{label}を選択",
      options=list(range(16)),
      index=cur,
      key=f"{state_key}_select",
      label_visibility="collapsed",
  )
  if selected_val != cur:
    st.session_state[state_key] = selected_val
    st.rerun()


st.subheader("個体値一括チェッカー")

uploaded_files = st.file_uploader(
    "個体値スクショをアップロード（複数可）",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if "iv_atk" not in st.session_state:
  st.session_state["iv_atk"] = 15
if "iv_def" not in st.session_state:
  st.session_state["iv_def"] = 15
if "iv_hp" not in st.session_state:
  st.session_state["iv_hp"] = 15

detected_summary = None
if uploaded_files:
  first_img = Image.open(uploaded_files[0])
  detected = extract_iv(first_img)
  if detected:
    detected_summary = f"{detected[0]}/{detected[1]}/{detected[2]}"
    if st.button("1枚目の自動読み取り値を反映する", use_container_width=True):
      st.session_state["iv_atk"], st.session_state["iv_def"], st.session_state["iv_hp"] = detected
      st.rerun()

st.markdown(
    f'<div class="iv-badge">選択中：{st.session_state["iv_atk"]}/{st.session_state["iv_def"]}/{st.session_state["iv_hp"]}'
    + (f"（自動推定：{detected_summary}）" if detected_summary else "")
    + "</div>",
    unsafe_allow_html=True,
)

render_iv_selector("こうげき", "iv_atk", 15)
render_iv_selector("ぼうぎょ", "iv_def", 15)
render_iv_selector("HP", "iv_hp", 15)

poke_name = st.text_input("ポケモン名（例：メルタン、ウッウ、ピクシー）", value="メルタン")
league_choice = st.selectbox(
    "リーグ",
    [
        ("スーパーリーグ（CP1500）", "1", 1500),
        ("ハイパーリーグ（CP2500）", "2", 2500),
        ("マスターリーグ（CP無制限）", "3", None),
    ],
    format_func=lambda x: x[0],
)
max_pl = st.select_slider("最大PL", options=[40.0, 50.0, 51.0], value=50.0)

if st.button("一括判定する", type="primary", use_container_width=True):
  ia, id_, ih = (
      st.session_state["iv_atk"],
      st.session_state["iv_def"],
      st.session_state["iv_hp"],
  )
  _, lg_code, cap = league_choice
  post_st, pre_n, pre_st = find_stats(poke_name)

  st.markdown(f"### 判定結果：{poke_name}（個体値 {ia}/{id_}/{ih}）")
  if post_st:
    ba, bd, bh = post_st
    best_pl, best_cp, best_sp = None, None, -1.0
    p = 1.0
    while p <= max_pl:
      cp = calc_cp(ba, bd, bh, ia, id_, ih, p)
      if cap is None or cp <= cap:
        cpm = get_cpm(p)
        sp = ((ba + ia) * cpm) * ((bd + id_) * cpm) * ((bh + ih) * cpm)
        if sp > best_sp:
          best_sp = sp
          best_pl = p
          best_cp = cp
      else:
        break
      p = round(p + 0.5, 1)

    if best_pl is not None:
      info_text = f"最大育成CP：**{best_cp}**（PL **{best_pl}**）"
      if pre_st:
        pre_cp = calc_cp(*pre_st, ia, id_, ih, best_pl)
        info_text += f" / 進化前（{pre_n}）同PL換算CP：**{pre_cp}**"
      st.success(info_text)
    else:
      st.warning("CP上限内で育成可能なPLが見つかりませんでした。")
  else:
    st.info("種族値DBに一致しないため、そのまま丸ボタン選択の個体値で判定できます。")

  ranks = fetch_9db_top_ranks(poke_name, lg_code, max_pl)
  if ranks:
    st.markdown("**参考ランク表**")
    st.dataframe(pd.DataFrame(ranks), use_container_width=True, hide_index=True)
