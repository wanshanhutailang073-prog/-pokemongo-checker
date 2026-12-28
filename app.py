import io
import json
import math
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup
from google import genai
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
import requests
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="個体値一括チェッカー", layout="centered")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.2rem;
        padding-left: 0.65rem;
        padding-right: 0.65rem;
    }
    div[data-testid="stRadio"] > div {
        flex-direction: row;
        gap: 0.4rem;
    }
    div[data-testid="stRadio"] > div > label {
        flex: 1;
        justify-content: center;
        border: 1px solid rgba(150,150,150,0.45);
        border-radius: 999px;
        padding: 0.35rem 0.6rem;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

for k, v in [
    ("view_mode", "個体値チェッカー"),
    ("url_input", ""),
    ("url_history", []),
    ("input_gen", 0),
    ("ref_gen", 0),
    ("last_url", ""),
    ("history_picker", ""),
    ("saved_ivs", []),
    ("best_iv_record", None),
    ("confirm_delete_best", False),
]:
  if k not in st.session_state:
    st.session_state[k] = v

qp = st.query_params
for k, sk in [("atk", "iv_atk"), ("def", "iv_def"), ("hp", "iv_hp")]:
  if sk not in st.session_state:
    if k in qp and qp[k].isdigit() and 0 <= int(qp[k]) <= 15:
      st.session_state[sk] = int(qp[k])
    else:
      st.session_state[sk] = None


def sync_qp_from_state():
  for k, sk in [("atk", "iv_atk"), ("def", "iv_def"), ("hp", "iv_hp")]:
    v = st.session_state.get(sk)
    if v is not None:
      st.query_params[k] = str(v)
    elif k in st.query_params:
      del st.query_params[k]


def reset_current_selection():
  st.session_state.input_gen += 1
  st.session_state.iv_atk = None
  st.session_state.iv_def = None
  st.session_state.iv_hp = None
  for k in ("atk", "def", "hp"):
    if k in st.query_params:
      del st.query_params[k]


def clear_ref_shots():
  st.session_state.ref_gen += 1


def reset_all_inputs():
  reset_current_selection()
  clear_ref_shots()
  st.session_state.saved_ivs = []
  st.session_state.best_iv_record = None
  st.session_state.confirm_delete_best = False


def on_url_change():
  new_url = st.session_state.url_input.strip()
  if new_url != st.session_state.last_url:
    st.session_state.last_url = new_url
    reset_current_selection()


def clear_url():
  st.session_state.url_input = ""
  st.session_state.last_url = ""
  reset_current_selection()


def apply_history_url(picked):
  picked = (picked or "").strip()
  if picked and picked != st.session_state.url_input:
    st.session_state.url_input = picked
    st.session_state.last_url = picked
    reset_current_selection()
  st.session_state.history_picker = ""


def on_history_pick():
  apply_history_url(st.session_state.get("history_picker", ""))


def add_url_history(u, label):
  u = u.strip()
  if not u.startswith("http"):
    return
  disp = label.strip() if label and label.strip() else u
  hist = [x for x in st.session_state.url_history if x["url"] != u]
  hist.insert(0, {"url": u, "label": disp})
  st.session_state.url_history = hist[:25]


def save_iv_tuple(iv_tuple):
  if not iv_tuple or len(iv_tuple) != 3:
    return
  tup = (int(iv_tuple[0]), int(iv_tuple[1]), int(iv_tuple[2]))
  if tup not in st.session_state.saved_ivs:
    st.session_state.saved_ivs.append(tup)


def extract_best_rank_num(rank_str):
  m = re.search(r"(\d+)\s*位", str(rank_str or ""))
  if m:
    return int(m.group(1))
  m2 = re.search(r"(\d+)", str(rank_str or ""))
  return int(m2.group(1)) if m2 else None


def consider_best_iv(iv_str, rank_str, source_label, where_label):
  iv_match = re.fullmatch(
      r"\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})\s*",
      str(iv_str or ""),
  )
  if not iv_match:
    return
  tup = (int(iv_match.group(1)), int(iv_match.group(2)), int(iv_match.group(3)))
  if not all(0 <= x <= 15 for x in tup):
    return
  r_num = extract_best_rank_num(rank_str)
  if r_num is None or r_num <= 0:
    return

  cur = st.session_state.best_iv_record
  if cur is None or r_num < cur["rank_num"]:
    st.session_state.best_iv_record = {
        "iv_tuple": tup,
        "iv_str": f"{tup[0]}/{tup[1]}/{tup[2]}",
        "rank_num": r_num,
        "rank_str": f"{r_num}位",
        "source": source_label,
        "where": where_label,
    }
    st.session_state.confirm_delete_best = False


def render_best_iv_card(key_prefix, show_save_button=True):
  b = st.session_state.best_iv_record
  if not b:
    return

  col_msg, col_trash = st.columns([7, 1], vertical_alignment="center")
  with col_msg:
    st.info(
        f"🏆 **最高順位記録**：**{b['iv_str']}**（**{b['rank_str']}** /"
        f" {b['source']}・{b['where']}）"
    )
  with col_trash:
    if st.button(
        "🗑️",
        key=f"{key_prefix}_best_trash",
        help="最高順位の記録を削除",
        use_container_width=True,
    ):
      st.session_state.confirm_delete_best = True
      st.rerun()

  if st.session_state.confirm_delete_best:
    st.warning(
        f"最高順位（{b['iv_str']}・{b['rank_str']}）の記録を消しますか？"
    )
    c_yes, c_no = st.columns(2)
    with c_yes:
      if st.button(
          "はい、消す",
          key=f"{key_prefix}_best_confirm_yes",
          type="primary",
          use_container_width=True,
      ):
        st.session_state.best_iv_record = None
        st.session_state.confirm_delete_best = False
        st.rerun()
    with c_no:
      if st.button(
          "キャンセル",
          key=f"{key_prefix}_best_confirm_no",
          use_container_width=True,
      ):
        st.session_state.confirm_delete_best = False
        st.rerun()

  if show_save_button:
    if st.button(
        "📌 保存リストに追加",
        key=f"{key_prefix}_best_save",
        use_container_width=True,
    ):
      save_iv_tuple(b["iv_tuple"])
      st.rerun()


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


def calc_pre_evo_limit_text(post_st, pre_n, pre_st, iv, cap, max_pl=50.0):
  if not pre_st or not iv:
    return "-"
  if cap and post_st:
    over_pl = None
    p_scan = 1.0
    while p_scan <= 51.0:
      if calc_cp(*post_st, *iv, p_scan) > cap:
        over_pl = p_scan
        break
      p_scan = round(p_scan + 0.5, 1)
    if over_pl is not None:
      limit_cp = calc_cp(*pre_st, *iv, over_pl)
      return f"{pre_n or '進化前'}：CP {limit_cp}以上は超過"
    return f"{pre_n or '進化前'}：超過なし(最大PL{max_pl:g})"
  limit_cp = calc_cp(*pre_st, *iv, max_pl)
  return f"{pre_n or '進化前'}：PL{max_pl:g}時CP {limit_cp}目安"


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
        "https://pogoapi.net/api/v1/pokemon_stats.json", timeout=8
    ).json()
    er = requests.get(
        "https://pogoapi.net/api/v1/pokemon_evolutions.json", timeout=8
    ).json()
    gh = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species_names.csv"
    jt = requests.get(gh, timeout=8).text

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
      jp_name or "",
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


def extract_info(soup, url):
  name, cond = "", ""
  for tag in [soup.find("h1"), soup.find("h2"), soup.title]:
    if not tag:
      continue
    t = tag.get_text(" ", strip=True)
    if "の個体値" in t:
      name = t.split("の個体値")[0].strip()
      break
    m = re.search(
        r"([^\s（(【]+)\s*[（(](?:スーパー|ハイパー|マスター|リトル)", t
    )
    if m:
      name = m.group(1).strip()
      break

  if not name:
    sel = soup.find("select", {"id": "id"}) or soup.find(
        "select", {"name": "id"}
    )
    if sel and sel.find("option", selected=True):
      name = sel.find("option", selected=True).get_text(strip=True)

  full_text = soup.get_text("\n", strip=True)
  m_cond = re.search(r"(【(?:与ダメ|被ダメ)条件】[^\n]+)", full_text)
  if m_cond:
    cond = m_cond.group(1).strip()
  else:
    for h3 in soup.find_all("h3"):
      t = h3.get_text(strip=True)
      if (
          t
          and "ステータスで絞り込み" not in t
          and "個体値ランク" not in t
      ):
        cond = t
        break

  qs = parse_qs(urlparse(url).query)
  lc = qs.get("lg", [""])[0]
  lg = {"1": "スーパー", "2": "ハイパー", "3": "マスター", "0": "リトル"}.get(
      lc, ""
  )
  cap = {"1": 1500, "2": 2500, "0": 500}.get(lc, None)
  max_pl = parse_pl(qs.get("maxpl", ["50"])[0]) or 50.0
  rn = name or f"ID:{qs.get('id', ['不明'])[0]}"
  return rn, (f"{rn}（{lg}）" if lg else rn), cond, cap, max_pl


def parse_rank_table(soup):
  rmap = {}
  for tr in soup.find_all("tr"):
    tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
    if len(tds) < 6:
      continue
    r_num = parse_int(tds[0])
    if r_num is None or r_num <= 0 or not re.fullmatch(r"\d+\s*位?", tds[0]):
      continue
    if not (tds[1].isdigit() and tds[2].isdigit() and tds[3].isdigit()):
      continue
    ia, id_, ih = int(tds[1]), int(tds[2]), int(tds[3])
    if not (0 <= ia <= 15 and 0 <= id_ <= 15 and 0 <= ih <= 15):
      continue
    k = (ia, id_, ih)
    if k not in rmap:
      rmap[k] = {"r": r_num, "pl": tds[4], "cp": tds[5]}
  return rmap


@st.cache_data(ttl=3600)
def query_9db_single_iv(base_url, ia, id_, ih):
  parsed = urlparse(base_url)
  qs = parse_qs(parsed.query, keep_blank_values=True)
  qs["atk"] = [str(ia)]
  qs["def"] = [str(id_)]
  qs["hp"] = [str(ih)]
  new_query = urlencode(qs, doseq=True)
  target_url = urlunparse(parsed._replace(query=new_query))

  ua = (
      "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
      " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
      " Safari/604.1"
  )
  soup = BeautifulSoup(
      requests.get(target_url, headers={"User-Agent": ua}, timeout=10).content,
      "html.parser",
  )

  iv_str = f"{ia}/{id_}/{ih}"
  for tr in soup.find_all("tr"):
    tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
    if len(tds) >= 4 and tds[0].replace(" ", "") == iv_str:
      m_pl = re.search(r"PL\s*(\d+(?:\.\d+)?)", tds[1])
      m_cp = re.search(r"CP\s*(\d+)", tds[1])
      pl_val = float(m_pl.group(1)) if m_pl else None
      cp_str = f"CP{m_cp.group(1)}" if m_cp else tds[1]
      rank_str = tds[3]
      return {
          "rank_disp": rank_str,
          "pl": pl_val,
          "cp": cp_str,
          "in_cond": "位" in rank_str,
      }
  return None


def extract_iv_fallback(img):
  arr = np.array(img.convert("RGB"))
  h, w = arr.shape[:2]
  card = arr[int(h * 0.65) : int(h * 0.88), int(w * 0.08) : int(w * 0.52)]
  r, g, b = (
      card[:, :, 0].astype(int),
      card[:, :, 1].astype(int),
      card[:, :, 2].astype(int),
  )
  gauge = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
  ch, cw = card.shape[:2]
  gx1, gx2 = int(cw * 0.08), int(cw * 0.88)
  g_area, gw = gauge[:, gx1:gx2], gx2 - gx1
  w_rows = np.where(
      ((r > 235) & (g > 235) & (b > 235)).mean(axis=1) > 0.5
  )[0]
  if len(w_rows) < 20 or (w_rows[-1] - w_rows[0]) < 50:
    return None
  top_y, card_h = w_rows[0], w_rows[-1] - w_rows[0]
  ivs = []
  for br in [0.31, 0.58, 0.85]:
    yc = int(top_y + card_h * br)
    xs = np.where(g_area[max(0, yc - 2) : min(ch, yc + 3), :].any(axis=0))[0]
    ivs.append(
        0
        if (len(xs) == 0 or xs[0] > gw * 0.15)
        else max(0, min(15, int(round((xs[-1] / gw) * 15))))
    )
  return tuple(ivs)


def get_gemini_api_key():
  try:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
      return str(st.secrets["GEMINI_API_KEY"]).strip()
  except Exception:
    pass
  return ""


def enhance_for_digits(pil_img):
  sharp = pil_img.filter(ImageFilter.SHARPEN)
  sharp = ImageEnhance.Contrast(sharp).enhance(1.15)
  sharp = ImageEnhance.Sharpness(sharp).enhance(1.2)
  return sharp


def pil_to_jpeg_bytes(pil_img, max_side=1800, quality=92):
  img = pil_img.convert("RGB")
  w, h = img.size
  if max(w, h) > max_side:
    ratio = max_side / float(max(w, h))
    img = img.resize(
        (max(1, int(w * ratio)), max(1, int(h * ratio))),
        Image.Resampling.LANCZOS,
    )
  buf = io.BytesIO()
  img.save(buf, format="JPEG", quality=quality)
  return buf.getvalue()


def build_rank_image_variants(pil_img):
  """横長2表に強い分割：元画像・左半分・右半分"""
  img = pil_img.convert("RGB")
  w, h = img.size
  variants = [("元画像", pil_to_jpeg_bytes(img, max_side=1800, quality=92))]
  if w >= h * 1.25:
    mid = w // 2
    overlap = int(w * 0.04)
    variants.append((
        "左の表",
        pil_to_jpeg_bytes(
            img.crop((0, 0, min(w, mid + overlap), h)),
            max_side=1600,
            quality=92,
        ),
    ))
    variants.append((
        "右の表",
        pil_to_jpeg_bytes(
            img.crop((max(0, mid - overlap), 0, w, h)),
            max_side=1600,
            quality=92,
        ),
    ))
  return variants


def crop_iv_gauge_bytes(pil_img):
  img = pil_img.convert("RGB")
  w, h = img.size
  crop = enhance_for_digits(
      img.crop((int(w * 0.04), int(h * 0.58), int(w * 0.62), int(h * 0.90)))
  )
  return pil_to_jpeg_bytes(crop, max_side=1200, quality=90)


def _parse_json_dict(raw_text):
  cleaned = re.sub(
      r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip(), flags=re.S
  ).strip()
  try:
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
      return parsed
  except Exception:
    pass
  return None


@st.cache_data(ttl=3600)
def ask_gemini_read_my_screenshots(api_key, shot_payloads_tuple):
  client = genai.Client(api_key=api_key)
  contents = [
      "\n".join([
          (
              "ポケモンGOの個体値（こうげき・ぼうぎょ・HPの3本ゲージ、各0〜15）を正確に読み取ってください。"
          ),
          "必ず以下のJSON形式のみで返答してください。",
          json.dumps(
              {
                  "shots": [
                      {
                          "name": "ファイル名",
                          "pokemon": "ポケモン名",
                          "atk": 0,
                          "def": 2,
                          "hp": 15,
                      }
                  ]
              },
              ensure_ascii=False,
          ),
      ])
  ]
  for item_json in shot_payloads_tuple:
    obj = json.loads(item_json)
    contents.append(f"[スクショ: {obj['name']}]")
    contents.append(
        genai.types.Part.from_bytes(
            data=bytes.fromhex(obj["crop_hex"]), mime_type="image/jpeg"
        )
    )

  resp = client.models.generate_content(
      model="gemini-3.5-flash-lite",
      contents=contents,
  )
  parsed = _parse_json_dict(resp.text)
  if parsed and isinstance(parsed.get("shots"), list):
    return parsed["shots"]
  return []


@st.cache_data(ttl=3600)
def ask_gemini_extract_rank_table(api_key, rank_variants_tuple):
  """画像内の個体値表から行データだけを抽出する（照合はPython側で行う）。"""
  client = genai.Client(api_key=api_key)

  prompt = "\n".join([
      "画像内のポケモンGO個体値表（左右2表ある場合は両方、赤枠の内外もすべて）から行を読み取り、JSONのみで返してください。",
      "指定個体値との照合や、存在しない行の創作はしないでください。",
      json.dumps(
          {
              "pokemon": "対象ポケモン名",
              "cp_cap": 1500,
              "entries": [
                  {
                      "atk": 0,
                      "def": 15,
                      "hp": 15,
                      "rank": "4位(11)",
                      "location": "左の表",
                      "detail": "PL29.5 / CP1489 / 赤枠外",
                  }
              ],
          },
          ensure_ascii=False,
      ),
  ])

  contents = [prompt]
  for label, rb in rank_variants_tuple:
    contents.append(f"[順位表画像: {label}]")
    contents.append(
        genai.types.Part.from_bytes(data=rb, mime_type="image/jpeg")
    )

  resp = client.models.generate_content(
      model="gemini-3.5-flash-lite",
      contents=contents,
  )
  parsed = _parse_json_dict(resp.text)
  if not parsed or not isinstance(parsed.get("entries"), list):
    return {"pokemon": "", "cp_cap": None, "entries": [], "raw": resp.text or ""}

  cleaned_entries = []
  for e in parsed["entries"]:
    try:
      a, d, h = int(e["atk"]), int(e["def"]), int(e["hp"])
    except Exception:
      continue
    if not (0 <= a <= 15 and 0 <= d <= 15 and 0 <= h <= 15):
      continue
    cleaned_entries.append({
        "iv": (a, d, h),
        "rank": str(e.get("rank") or "-").strip(),
        "location": str(e.get("location") or "-").strip(),
        "detail": str(e.get("detail") or "").strip(),
    })

  return {
      "pokemon": str(parsed.get("pokemon") or "").strip(),
      "cp_cap": parsed.get("cp_cap"),
      "entries": cleaned_entries,
      "raw": "",
  }


def match_targets_against_entries(items, entries):
  """指定した個体値（items）だけを、抽出済みentriesとPython側で完全一致照合する。"""
  entry_map = {}
  for e in entries:
    iv = e["iv"]
    if iv not in entry_map:
      entry_map[iv] = e

  results = []
  matched_count = 0
  for it in items:
    src = it["src"]
    iv = it["iv"]
    if iv is None:
      results.append({
          "source": src,
          "iv": "読み取り失敗",
          "found": "なし",
          "rank": "-",
          "location": "-",
          "detail": "個体値を確定できませんでした",
          "iv_tuple": None,
      })
      continue

    iv_str = f"{iv[0]}/{iv[1]}/{iv[2]}"
    hit = entry_map.get(iv)
    if hit:
      matched_count += 1
      results.append({
          "source": src,
          "iv": iv_str,
          "found": "あり",
          "rank": hit["rank"],
          "location": hit["location"],
          "detail": hit["detail"] or "表で完全一致",
          "iv_tuple": iv,
      })
    else:
      results.append({
          "source": src,
          "iv": iv_str,
          "found": "なし",
          "rank": "該当なし",
          "location": "-",
          "detail": "抽出された表に完全一致なし",
          "iv_tuple": iv,
      })

  summary = (
      f"指定{len(items)}件中、完全一致は{matched_count}件"
      f"（抽出行数: {len(entries)}行）"
  )
  return results, summary


def render_circle_iv_selector(atk_v, def_v, hp_v, gen_num):
  atk_js = "null" if atk_v is None else str(atk_v)
  def_js = "null" if def_v is None else str(def_v)
  hp_js = "null" if hp_v is None else str(hp_v)

  html = f"""
  <div id="iv-picker-{gen_num}" style="font-family: -apple-system, BlinkMacSystemFont, sans-serif; color: inherit; padding-bottom: 6px;">
    <div style="font-size: 13px; font-weight: 700; margin-bottom: 8px;">
      選択中：<span id="iv-summary">
        {(str(atk_v) if atk_v is not None else "?")} /
        {(str(def_v) if def_v is not None else "?")} /
        {(str(hp_v) if hp_v is not None else "?")}
      </span>
    </div>
    <div id="rows-container"></div>
  </div>

  <script>
  (function() {{
    const state = {{
      atk: {atk_js},
      def: {def_js},
      hp: {hp_js}
    }};
    const rowsDef = [
      {{ key: "atk", label: "こうげき" }},
      {{ key: "def", label: "ぼうぎょ" }},
      {{ key: "hp",  label: "HP" }}
    ];

    const container = document.getElementById("rows-container");
    const summary = document.getElementById("iv-summary");

    function updateUrlParams() {{
      try {{
        const url = new URL(window.parent.location.href);
        ["atk", "def", "hp"].forEach(k => {{
          if (state[k] !== null && state[k] !== undefined) {{
            url.searchParams.set(k, String(state[k]));
          }} else {{
            url.searchParams.delete(k);
          }}
        }});
        window.parent.history.replaceState({{}}, "", url.toString());
      }} catch (e) {{}}
    }}

    function render() {{
      summary.textContent =
        (state.atk !== null ? state.atk : "?") + " / " +
        (state.def !== null ? state.def : "?") + " / " +
        (state.hp  !== null ? state.hp  : "?");

      container.innerHTML = "";
      rowsDef.forEach(r => {{
        const rowWrap = document.createElement("div");
        rowWrap.style.marginBottom = "10px";

        const lbl = document.createElement("div");
        lbl.textContent = r.label;
        lbl.style.fontSize = "12px";
        lbl.style.fontWeight = "600";
        lbl.style.marginBottom = "5px";
        lbl.style.opacity = "0.9";
        rowWrap.appendChild(lbl);

        const strip = document.createElement("div");
        strip.style.display = "flex";
        strip.style.gap = "3px";
        strip.style.padding = "2px 0";
        strip.style.alignItems = "center";

        for (let n = 0; n <= 15; n++) {{
          const selected = (state[r.key] === n);
          const btn = document.createElement("button");
          btn.type = "button";
          btn.textContent = String(n);
          btn.style.flex = "1 1 0";
          btn.style.minWidth = "0";
          btn.style.height = "22px";
          btn.style.borderRadius = "999px";
          btn.style.border = selected ? "1.5px solid #c94a4a" : "1px solid rgba(150,150,150,0.4)";
          btn.style.background = selected ? "#e56b6f" : "rgba(229,107,111,0.28)";
          btn.style.color = selected ? "#ffffff" : "inherit";
          btn.style.fontSize = "11px";
          btn.style.fontWeight = selected ? "800" : "600";
          btn.style.padding = "0";
          btn.style.cursor = "pointer";
          btn.style.lineHeight = "20px";
          btn.style.textAlign = "center";

          btn.addEventListener("click", () => {{
            state[r.key] = (state[r.key] === n) ? null : n;
            updateUrlParams();
            render();
          }});

          strip.appendChild(btn);
        }}

        rowWrap.appendChild(strip);
        container.appendChild(rowWrap);
      }});
    }}

    render();
  }})();
  </script>
  """
  components.html(html, height=220, scrolling=False)


st.subheader("個体値一括チェッカー")

view_mode = st.radio(
    "表示モード",
    options=["個体値チェッカー", "履歴"],
    key="view_mode",
    horizontal=True,
    label_visibility="collapsed",
)

if view_mode == "履歴":
  st.markdown("#### 📌 保存した個体値")
  if not st.session_state.saved_ivs:
    st.caption("保存した個体値はありません。")
  else:
    if st.button(
        "🗑️ 保存個体値を全削除",
        key="hist_del_all_saved_ivs",
        use_container_width=True,
    ):
      st.session_state.saved_ivs = []
      st.rerun()
    for idx, siv in enumerate(list(st.session_state.saved_ivs)):
      sc1, sc2 = st.columns([5, 1])
      with sc1:
        st.write(f"・ **{siv[0]}/{siv[1]}/{siv[2]}**")
      with sc2:
        if st.button("削除", key=f"hist_del_siv_{idx}", use_container_width=True):
          st.session_state.saved_ivs.pop(idx)
          st.rerun()

  if st.session_state.best_iv_record:
    st.markdown("#### 🏆 最高順位記録")
    render_best_iv_card("hist", show_save_button=False)

  st.markdown("---")
  st.markdown("#### 🕒 URL履歴（タップで貼り付け）")
  if not st.session_state.url_history:
    st.caption("URL履歴はありません。")
  else:
    if st.button(
        "🗑️ URL履歴を一括削除",
        key="hist_del_all_urls",
        use_container_width=True,
    ):
      st.session_state.url_history = []
      st.rerun()
    for idx, item in enumerate(st.session_state.url_history):
      uc1, uc2 = st.columns([5, 1])
      with uc1:
        if st.button(
            item["label"],
            key=f"hist_use_url_{idx}",
            use_container_width=True,
        ):
          apply_history_url(item["url"])
          st.session_state.view_mode = "個体値チェッカー"
          st.rerun()
        st.caption(item["url"])
      with uc2:
        if st.button("消す", key=f"hist_rm_url_{idx}", use_container_width=True):
          st.session_state.url_history.pop(idx)
          st.rerun()

else:
  c1, c2 = st.columns([6, 1])
  with c1:
    url = st.text_input(
        "URL",
        key="url_input",
        on_change=on_url_change,
        placeholder="URLを貼り付け",
        label_visibility="collapsed",
    )
  with c2:
    st.button("✕", on_click=clear_url, use_container_width=True)

  ref_files = st.file_uploader(
      "順位表・厳選ラインの画像を貼り付け（1枚〜複数OK）",
      type=["png", "jpg", "jpeg", "webp"],
      accept_multiple_files=True,
      key=f"ref_files_{st.session_state.ref_gen}",
  )
  if ref_files:
    st.button(
        "🖼️ 貼った画像を消す",
        on_click=clear_ref_shots,
        use_container_width=True,
    )

  if st.session_state.url_history:
    hist_map = {
        item["url"]: item["label"] for item in st.session_state.url_history
    }
    hist_urls = [""] + [item["url"] for item in st.session_state.url_history]
    st.selectbox(
        "🕒 使ったURLの履歴",
        options=hist_urls,
        key="history_picker",
        on_change=on_history_pick,
        format_func=lambda u: (
            "履歴からポケモンを選ぶ..." if u == "" else hist_map.get(u, u)
        ),
        label_visibility="collapsed",
    )

  gen = st.session_state.input_gen
  files = st.file_uploader(
      "自分の個体値スクショ（複数OK）",
      type=["png", "jpg", "jpeg", "webp"],
      accept_multiple_files=True,
      key=f"files_{gen}",
  )

  render_circle_iv_selector(
      st.session_state.iv_atk,
      st.session_state.iv_def,
      st.session_state.iv_hp,
      gen,
  )

  qp_now = st.query_params
  cur_atk = (
      int(qp_now["atk"])
      if "atk" in qp_now
      and qp_now["atk"].isdigit()
      and 0 <= int(qp_now["atk"]) <= 15
      else st.session_state.iv_atk
  )
  cur_def = (
      int(qp_now["def"])
      if "def" in qp_now
      and qp_now["def"].isdigit()
      and 0 <= int(qp_now["def"]) <= 15
      else st.session_state.iv_def
  )
  cur_hp = (
      int(qp_now["hp"])
      if "hp" in qp_now
      and qp_now["hp"].isdigit()
      and 0 <= int(qp_now["hp"]) <= 15
      else st.session_state.iv_hp
  )

  has_selected_iv = (
      cur_atk is not None and cur_def is not None and cur_hp is not None
  )

  save_col, clear_sel_col = st.columns(2)
  with save_col:
    if st.button(
        "💾 この個体値を保存",
        use_container_width=True,
        disabled=not has_selected_iv,
    ):
      save_iv_tuple((cur_atk, cur_def, cur_hp))
      reset_current_selection()
      st.rerun()
  with clear_sel_col:
    if st.button(
        "🧹 選択クリア",
        use_container_width=True,
    ):
      reset_current_selection()
      st.rerun()

  if st.session_state.saved_ivs:
    st.caption(
        "📌 保存した個体値："
        + " / ".join(
            f"{a}/{d}/{h}" for a, d, h in st.session_state.saved_ivs
        )
    )

  render_best_iv_card("main", show_save_button=True)

  has_any_iv_touch = (
      cur_atk is not None
      or cur_def is not None
      or cur_hp is not None
      or bool(st.session_state.saved_ivs)
      or bool(st.session_state.best_iv_record)
      or bool(ref_files)
  )

  if files or has_any_iv_touch:
    st.button(
        "🗑️ 入力・保存をすべてリセット",
        on_click=reset_all_inputs,
        use_container_width=True,
    )

  st.write("")

  if st.button("一括判定する", type="primary", use_container_width=True):
    st.session_state.iv_atk = cur_atk
    st.session_state.iv_def = cur_def
    st.session_state.iv_hp = cur_hp
    sync_qp_from_state()

    use_url = url.strip().startswith("http")
    use_ref_img = bool(ref_files)
    api_key = get_gemini_api_key()

    iv_candidates = []
    for siv in st.session_state.saved_ivs:
      iv_candidates.append({"src": "保存した個体値", "iv": siv})
    if has_selected_iv:
      cand_now = (cur_atk, cur_def, cur_hp)
      if not any(x["iv"] == cand_now for x in iv_candidates):
        iv_candidates.append({"src": "丸数字選択", "iv": cand_now})

    if not use_url and not use_ref_img:
      st.error("URLを入れるか、順位表の画像を貼り付けてください。")
    elif not files and not iv_candidates:
      st.error(
          "自分の個体値スクショを入れるか、丸数字で個体値を選んでください（保存してもOK）。"
      )
    else:
      shot_items = []
      if files:
        shot_payloads = []
        pil_shots = []
        for f in files:
          img = Image.open(f).convert("RGB")
          pil_shots.append((f.name, img))
          crop_b = crop_iv_gauge_bytes(img)
          shot_payloads.append(
              json.dumps({"name": f.name, "crop_hex": crop_b.hex()})
          )

        ai_shots = []
        if api_key:
          with st.spinner("スクショを高速読み取り中..."):
            try:
              ai_shots = ask_gemini_read_my_screenshots(
                  api_key, tuple(shot_payloads)
              )
            except Exception:
              ai_shots = []

        for idx, (fname, img) in enumerate(pil_shots):
          iv_tup = None
          poke_label = ""
          if idx < len(ai_shots):
            s = ai_shots[idx]
            poke_label = (s.get("pokemon") or "").strip()
            try:
              a, d, h = int(s["atk"]), int(s["def"]), int(s["hp"])
              if 0 <= a <= 15 and 0 <= d <= 15 and 0 <= h <= 15:
                iv_tup = (a, d, h)
            except Exception:
              iv_tup = None
          if iv_tup is None:
            iv_tup = extract_iv_fallback(img)
          src_disp = f"{fname}（{poke_label}）" if poke_label else fname
          shot_items.append({"src": src_disp, "iv": iv_tup})

      items = shot_items + iv_candidates

      # =========================
      # 1. URL判定セクション（AI不使用・表/9db計算のみ）
      # =========================
      if use_url:
        st.markdown("---")
        st.header("🌐 URL判定の結果")
        with st.spinner("URLと個体値を解析中..."):
          try:
            ua = (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
                " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
                " Safari/604.1"
            )
            resp_web = requests.get(
                url.strip(), headers={"User-Agent": ua}, timeout=10
            )
            soup = BeautifulSoup(resp_web.content, "html.parser")
            raw_n, p_name, cond, cap, max_pl = extract_info(soup, url.strip())

            add_url_history(url.strip(), p_name)
            st.session_state.last_url = url.strip()

            post_st, pre_n, pre_st = find_stats(raw_n)
            rmap = parse_rank_table(soup)
            is_9db = "9db.jp" in url.strip()

            if not rmap and not is_9db and not post_st:
              st.warning("URL先の表が読み取れませんでした。")
            elif items:
              st.subheader(f"🔍 {p_name}")
              if cond:
                st.caption(f"条件：{cond}")

              if cap and pre_st and rmap:
                cps = []
                for iv_k, v in rmap.items():
                  pl_num = parse_pl(v["pl"])
                  if pl_num is not None:
                    cps.append(calc_cp(*pre_st, *iv_k, pl_num))
                if cps:
                  st.warning(
                      f"⚠️ **進化前（{pre_n}）のCP上限**：**CP"
                      f" {min(cps)}〜{max(cps)}** 以上だと進化後に **CP{cap} 超過**！"
                  )
                  st.code(f"{pre_n}&cp-{min(cps)-1}", language=None)

              rows = []
              for it in items:
                iv = it["iv"]
                if not iv:
                  rows.append({
                      "元": it["src"],
                      "個体値": "-",
                      "順位": "-",
                      "進化前上限": "-",
                      "進化後CP": "-",
                  })
                  continue

                ivs = f"{iv[0]}/{iv[1]}/{iv[2]}"
                pl_num = None
                after_cp = "-"
                rank_disp = "-"

                if iv in rmap:
                  inf = rmap[iv]
                  pl_num = parse_pl(inf["pl"])
                  after_cp = f"CP{inf['cp']} (PL{inf['pl']})"
                  rank_disp = f"{inf['r']}位"
                  consider_best_iv(
                      ivs, rank_disp, it["src"], f"URL表（{p_name}）"
                  )
                elif is_9db:
                  res_9db = query_9db_single_iv(url.strip(), *iv)
                  if res_9db:
                    pl_num = res_9db["pl"]
                    after_cp = (
                        f"{res_9db['cp']} (PL{pl_num:g})"
                        if pl_num is not None
                        else res_9db["cp"]
                    )
                    rank_disp = res_9db["rank_disp"]
                    consider_best_iv(
                        ivs, rank_disp, it["src"], f"9db（{p_name}）"
                    )
                else:
                  rows.append({
                      "元": it["src"],
                      "個体値": ivs,
                      "順位": "圏外",
                      "進化前上限": "-",
                      "進化後CP": "-",
                  })
                  continue

                ps = calc_pre_evo_limit_text(
                    post_st,
                    pre_n,
                    pre_st,
                    iv,
                    cap,
                    pl_num if pl_num is not None else max_pl,
                )

                rows.append({
                    "元": it["src"],
                    "個体値": ivs,
                    "順位": rank_disp,
                    "進化前上限": ps,
                    "進化後CP": after_cp,
                })

              st.dataframe(
                  pd.DataFrame(rows), use_container_width=True, hide_index=True
              )
          except Exception as e:
            st.error(f"URL解析エラー: {e}")

      # =========================
      # 2. 自分で貼った画像判定セクション（抽出＝AI / 照合＝Python）
      # =========================
      if use_ref_img:
        st.markdown("---")
        st.header("🖼️ 自分で貼った画像判定の結果")
        if not api_key:
          st.error("GEMINI_API_KEY が Streamlit Secrets に設定されていません。")
        else:
          with st.spinner("画像から表を抽出して照合中..."):
            try:
              rank_variants = []
              for rf in ref_files:
                img = Image.open(rf)
                rank_variants.extend(build_rank_image_variants(img))
              extracted = ask_gemini_extract_rank_table(
                  api_key,
                  tuple(rank_variants),
              )
              img_results, summary_text = match_targets_against_entries(
                  items, extracted["entries"]
              )

              det_poke = extracted["pokemon"]
              det_cap = extracted.get("cp_cap")
              try:
                det_cap_int = int(det_cap) if det_cap is not None else None
              except Exception:
                det_cap_int = None

              post_st, pre_n, pre_st = (
                  find_stats(det_poke) if det_poke else (None, "", None)
              )
              if pre_st:
                cap_disp = f"CP{det_cap_int} " if det_cap_int else ""
                st.caption(
                    f"⚠️ **進化前（{pre_n}）の目安**：このCP以上だと進化後に {cap_disp}超過に注意"
                )

              img_rows = []
              for r in img_results:
                if r["found"] == "あり" and r["iv_tuple"] is not None:
                  consider_best_iv(
                      r["iv"], r["rank"], r["source"], f"画像:{r['location']}"
                  )
                pre_limit_str = (
                    calc_pre_evo_limit_text(
                        post_st,
                        pre_n,
                        pre_st,
                        r["iv_tuple"],
                        det_cap_int,
                    )
                    if (r["iv_tuple"] and pre_st)
                    else "-"
                )
                img_rows.append({
                    "指定元": r["source"],
                    "個体値": r["iv"],
                    "完全一致": r["found"],
                    "順位": r["rank"],
                    "進化前上限": pre_limit_str,
                    "画像内のどこ": r["location"],
                    "メモ": r["detail"],
                })

              if img_rows:
                st.dataframe(
                    pd.DataFrame(img_rows),
                    use_container_width=True,
                    hide_index=True,
                )
              st.caption(f"画像まとめ：{summary_text}")

              with st.expander("AIが画像から抽出した表データを確認"):
                st.write(
                    [
                        {
                            "個体値": (
                                f"{e['iv'][0]}/{e['iv'][1]}/{e['iv'][2]}"
                            ),
                            "順位": e["rank"],
                            "場所": e["location"],
                            "メモ": e["detail"],
                        }
                        for e in extracted["entries"]
                    ]
                )
            except Exception as e:
              st.error(f"画像照合エラー: {e}")

      if st.session_state.best_iv_record:
        b = st.session_state.best_iv_record
        st.success(
            f"🏆 **ヒットした中で一番いい順位**：**{b['iv_str']}**（**{b['rank_str']}** /"
            f" {b['source']}・{b['where']}）を保存したよ！"
        )
