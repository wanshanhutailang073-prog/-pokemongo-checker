import math
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="個体値順位＆厳選チェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.4rem;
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
        min-height: 2.0rem !important;
        height: 2.0rem !important;
        padding: 0 !important;
        font-size: 0.8rem !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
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
        if (a_v, d_v, h_v) == (ia, id_, ih)
