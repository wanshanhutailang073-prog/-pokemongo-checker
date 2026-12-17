import math
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="個体値順位チェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 0.55rem !important;
        padding-bottom: 0.8rem !important;
        padding-left: 0.45rem !important;
        padding-right: 0.45rem !important;
        max-width: 560px !important;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.25rem !important;
    }
    h3, .stMarkdown p {
        margin-top: 0 !important;
        margin-bottom: 0.12rem !important;
        line-height: 1.2 !important;
    }
    .iv-badge {
        display: inline-block;
        background: #eef2ff;
        color: #1e3a8a;
        border: 1px solid #c7d2fe;
        border-radius: 999px;
        padding: 0.12rem 0.55rem;
        font-weight: 700;
        font-size: 0.78rem;
        margin-bottom: 0.15rem;
    }
    [data-testid="stPills"] > div,
    [data-testid="stPills"] [role="radiogroup"],
    [data-testid="stButtonGroup"] > div {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        gap: 0.16rem !important;
        padding-bottom: 0.1rem !important;
        -webkit-overflow-scrolling: touch;
    }
    [data-testid="stPills"] button,
    [data-testid="stButtonGroup"] button {
        flex: 0 0 auto !important;
        border-radius: 999px !important;
        min-width: 1.65rem !important;
        width: 1.65rem !important;
        height: 1.65rem !important;
        min-height: 1.65rem !important;
        padding: 0 !important;
        font-size: 0.7rem !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
    }
    [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 0.2rem !important;
        align-items: center !important;
    }
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 0 !important;
        min-width: 0 !important;
        width: auto !important;
    }
    div.stButton > button {
        border-radius: 999px !important;
        min-height: 1.65rem !important;
        height: 1.65rem !important;
        padding: 0.05rem 0.4rem !important;
        font-size: 0.74rem !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
    }
    div.stButton > button[kind="primary"] {
        min-height: 2.0rem !important;
        height: 2.0rem !important;
        font-size: 0.82rem !important;
    }
    [data-testid="stTextInput"] input {
        min-height: 1.9rem !important;
        height: 1.9rem !important;
        padding-top: 0.15rem !important;
        padding-bottom: 0.15rem !important;
        font-size: 0.8rem !important;
    }
    [data-testid="stFileUploader"] section {
        min-height: 2.1rem !important;
        padding: 0.25rem 0.5rem !important;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span[data-testid="stFileUploaderDropzoneInstructions"] > div > span:nth-child(2) {
        display: none !important;
    }
    [data-testid="stExpander"] summary {
        padding-top: 0.2rem !important;
        padding-bottom: 0.2rem !important;
        min-height: 1.8rem !important;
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


def normalize_url(raw_url, lg_code=None, max_pl=None):
  raw_url = (raw_url or "").strip()
  if not raw_url:
    return ""
  parsed = urlparse(raw_url)
  qs = parse_qs(parsed.query)
  if lg_code:
    qs["lg"] = [str(lg_code)]
  if max_pl:
    qs["maxpl"] = [str(max_pl)]
  new_query = urlencode(qs, doseq=True)
  return urlunparse(parsed._replace(query=new_query))


@st.cache_data(ttl=3600)
def fetch_ranks_from_url(target_url, ia, id_, ih):
  ua = (
      "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
      " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
      " Safari/604.1"
  )
  try:
    resp = requests.get(target_url, headers={"User-Agent": ua}, timeout=15)
    soup = BeautifulSoup(resp.content, "html.parser")
  except Exception as e:
    return [], None, f"URLの取得に失敗しました: {e}"

  title_text = soup.title.get_text(" ", strip=True) if soup.title else ""
  rows = []
  matched = None

  for tr in soup.find_all("tr"):
    tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
    if len(tds) >= 4:
      r_num = parse_int(tds[0])
      if r_num and tds[1].isdigit() and tds[2].isdigit() and tds[3].isdigit():
        a_v, d_v, h_v = int(tds[1]), int(tds[2]), int(tds[3])
        pl_v = tds[4] if len(tds) > 4 else "-"
        cp_v = tds[5] if len(tds) > 5 else "-"
        item = {
            "順位": f"{r_num}位",
            "個体値": f"{a_v}/{d_v}/{h_v}",
            "PL": pl_v,
            "CP": cp_v,
        }
        rows.append(item)
        if (a_v, d_v, h_v) == (ia, id_, ih) and matched is None:
          matched = item

  return rows[:20], matched, title_text


def init_state():
  if "url_text" not in st.session_state:
    st.session_state["url_text"] = "https://9db.jp/pokego/data/4357?lg=1&maxpl=50.0"
  if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
  if "iv_atk" not in st.session_state:
    st.session_state["iv_atk"] = 0
  if "iv_def" not in st.session_state:
    st.session_state["iv_def"] = 15
  if "iv_hp" not in st.session_state:
    st.session_state["iv_hp"] = 15
  if "detected_iv" not in st.session_state:
    st.session_state["detected_iv"] = None


def clear_urls():
  st.session_state["url_text"] = ""


def clear_photos_and_all_iv():
  st.session_state["uploader_key"] += 1
  st.session_state["url_text"] = ""
  st.session_state["detected_iv"] = None
  st.session_state["iv_atk"] = 0
  st.session_state["iv_def"] = 0
  st.session_state["iv_hp"] = 0
  for k in ("iv_atk_pills", "iv_def_pills", "iv_hp_pills"):
    if k in st.session_state:
      st.session_state[k] = 0


def render_iv_selector_one_row(label, state_key):
  cur = st.session_state[state_key]
  st.markdown(f"**{label}：{cur}**")
  if hasattr(st, "pills"):
    picked = st.pills(
        label=f"{label}の個体値",
        options=list(range(16)),
        default=cur,
        key=f"{state_key}_pills",
        label_visibility="collapsed",
    )
    if picked is not None and int(picked) != cur:
      st.session_state[state_key] = int(picked)
      st.rerun()
  else:
    cols = st.columns(16)
    for idx, col in enumerate(cols):
      btn_label = f"●{idx}" if idx == cur else str(idx)
      if col.button(btn_label, key=f"{state_key}_{idx}", use_container_width=True):
        st.session_state[state_key] = idx
        st.rerun()


init_state()

c_title, c_badge = st.columns([1.3, 1.0])
with c_title:
  st.markdown("### 順位チェッカー")
with c_badge:
  st.markdown(
      f'<div class="iv-badge">選択：{st.session_state["iv_atk"]}/{st.session_state["iv_def"]}/{st.session_state["iv_hp"]}</div>',
      unsafe_allow_html=True,
  )

st.text_input("URL", key="url_text", label_visibility="collapsed", placeholder="順位ページのURLを貼付")

uploaded_files = st.file_uploader(
    "スクショ",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state['uploader_key']}",
    label_visibility="collapsed",
)

b1, b2 = st.columns(2)
with b1:
  st.button("URL全削除", on_click=clear_urls, use_container_width=True)
with b2:
  st.button("写真・個体値全削除", on_click=clear_photos_and_all_iv, use_container_width=True)

if uploaded_files:
  first_img = Image.open(uploaded_files[0])
  detected = extract_iv(first_img)
  st.session_state["detected_iv"] = detected
else:
  st.session_state["detected_iv"] = None

detected = st.session_state["detected_iv"]
if detected:
  if st.button(f"自動読取 {detected[0]}/{detected[1]}/{detected[2]} を反映", use_container_width=True):
    st.session_state["iv_atk"], st.session_state["iv_def"], st.session_state["iv_hp"] = detected
    for k, v in zip(("iv_atk_pills", "iv_def_pills", "iv_hp_pills"), detected):
      if k in st.session_state:
        st.session_state[k] = v
    st.rerun()

render_iv_selector_one_row("こうげき", "iv_atk")
render_iv_selector_one_row("ぼうぎょ", "iv_def")
render_iv_selector_one_row("HP", "iv_hp")

with st.expander("詳細設定（リーグ・最大PL・ポケモン名）"):
  poke_name = st.text_input("ポケモン名（任意）", value="")
  league_choice = st.selectbox(
      "リーグ",
      [
          ("URLのまま", None, None),
          ("スーパー（CP1500）", "1", 1500),
          ("ハイパー（CP2500）", "2", 2500),
          ("マスター（無制限）", "3", None),
      ],
      format_func=lambda x: x[0],
  )
  max_pl_choice = st.selectbox(
      "最大PL",
      [("URLのまま", None), ("40.0", 40.0), ("50.0", 50.0), ("51.0", 51.0)],
      format_func=lambda x: x[0],
  )

run_clicked = st.button("順位を確認する", type="primary", use_container_width=True)

if run_clicked:
  ia, id_, ih = (
      st.session_state["iv_atk"],
      st.session_state["iv_def"],
      st.session_state["iv_hp"],
  )
  _, lg_code, cap = league_choice
  _, max_pl_val = max_pl_choice
  final_url = normalize_url(st.session_state["url_text"], lg_code=lg_code, max_pl=max_pl_val)

  if not final_url:
    st.warning("URLを入力してください。")
  else:
    rows, matched, page_info = fetch_ranks_from_url(final_url, ia, id_, ih)
    if matched:
      st.success(
          f"**{ia}/{id_}/{ih}** → **{matched['順位']}**（PL: {matched['PL']} / CP: {matched['CP']}）"
      )
    elif rows:
      st.info(f"上位行に {ia}/{id_}/{ih} はありませんでした。")
    else:
      st.warning("表データを取得できませんでした。")

    if poke_name.strip():
      post_st, pre_n, pre_st = find_stats(poke_name.strip())
      if post_st and max_pl_val:
        ba, bd, bh = post_st
        best_pl, best_cp, best_sp = None, None, -1.0
        p = 1.0
        while p <= max_pl_val:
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
          msg = f"{poke_name.strip()}：最大CP **{best_cp}**（PL **{best_pl}**）"
          if pre_st:
            pre_cp = calc_cp(*pre_st, ia, id_, ih, best_pl)
            msg += f" / 進化前（{pre_n}）：**{pre_cp}**"
          st.info(msg)

    if rows:
      with st.expander("順位一覧を表示"):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
