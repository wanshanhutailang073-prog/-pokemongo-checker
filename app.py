import io
import math
import re
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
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
    </style>
    """,
    unsafe_allow_html=True,
)

if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "url_history" not in st.session_state:
  st.session_state.url_history = []
if "input_gen" not in st.session_state:
  st.session_state.input_gen = 0
if "ref_gen" not in st.session_state:
  st.session_state.ref_gen = 0
if "last_url" not in st.session_state:
  st.session_state.last_url = ""
if "history_picker" not in st.session_state:
  st.session_state.history_picker = ""
if "ref_iv_rank_note" not in st.session_state:
  st.session_state.ref_iv_rank_note = ""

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


def reset_inputs():
  st.session_state.input_gen += 1
  st.session_state.iv_atk = None
  st.session_state.iv_def = None
  st.session_state.iv_hp = None
  for k in ("atk", "def", "hp"):
    if k in st.query_params:
      del st.query_params[k]


def clear_ref_shots():
  st.session_state.ref_gen += 1
  st.session_state.ref_iv_rank_note = ""


def on_url_change():
  new_url = st.session_state.url_input.strip()
  if new_url != st.session_state.last_url:
    st.session_state.last_url = new_url
    reset_inputs()


def clear_url():
  st.session_state.url_input = ""
  st.session_state.last_url = ""
  reset_inputs()


def on_history_pick():
  picked = st.session_state.get("history_picker", "")
  if picked and picked != st.session_state.url_input:
    st.session_state.url_input = picked
    st.session_state.last_url = picked
    reset_inputs()
  st.session_state.history_picker = ""


def add_url_history(u, label):
  u = u.strip()
  if not u.startswith("http"):
    return
  disp = label.strip() if label and label.strip() else u
  hist = [x for x in st.session_state.url_history if x["url"] != u]
  hist.insert(0, {"url": u, "label": disp})
  st.session_state.url_history = hist[:25]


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
      requests.get(target_url, headers={"User-Agent": ua}, timeout=15).content,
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


def enhance_for_reading(pil_img):
  """小さな文字や数字を読み取りやすく拡大・高コントラスト化する。"""
  w, h = pil_img.size
  scale = 3 if max(w, h) < 1600 else 2
  up = pil_img.resize(
      (max(1, w * scale), max(1, h * scale)), Image.Resampling.LANCZOS
  )
  gray = ImageOps.grayscale(up)
  gray = ImageEnhance.Contrast(gray).enhance(1.8)
  gray = ImageEnhance.Sharpness(gray).enhance(2.0)
  return gray


def extract_iv(img):
  arr = np.array(img.convert("RGB"))
  h, w = arr.shape[:2]
  card = arr[int(h * 0.65) : int(h * 0.88), int(w * 0.08) : int(w * 0.52)]
  if card.size == 0:
    return None
  r, g, b = (
      card[:, :, 0].astype(int),
      card[:, :, 1].astype(int),
      card[:, :, 2].astype(int),
  )
  gauge = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
  ch, cw = card.shape[:2]
  gx1, gx2 = int(cw * 0.08), int(cw * 0.88)
  if gx2 <= gx1:
    return None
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


def build_digit_templates():
  """0〜9のビットマップテンプレートを作成する。"""
  raw = {
      "0": [
          ".#####.",
          "##...##",
          "##..###",
          "##.#.##",
          "###..##",
          "##...##",
          ".#####.",
      ],
      "1": [
          "...##..",
          "..###..",
          ".####..",
          "...##..",
          "...##..",
          "...##..",
          ".######",
      ],
      "2": [
          ".#####.",
          "##...##",
          ".....##",
          "..####.",
          ".##....",
          "##.....",
          "#######",
      ],
      "3": [
          ".#####.",
          "##...##",
          ".....##",
          "..####.",
          ".....##",
          "##...##",
          ".#####.",
      ],
      "4": [
          "....###",
          "...####",
          "..##.##",
          ".##..##",
          "#######",
          ".....##",
          ".....##",
      ],
      "5": [
          "#######",
          "##.....",
          "######.",
          ".....##",
          ".....##",
          "##...##",
          ".#####.",
      ],
      "6": [
          "..####.",
          ".##....",
          "##.....",
          "######.",
          "##...##",
          "##...##",
          ".#####.",
      ],
      "7": [
          "#######",
          ".....##",
          "....##.",
          "...##..",
          "..##...",
          "..##...",
          "..##...",
      ],
      "8": [
          ".#####.",
          "##...##",
          "##...##",
          ".#####.",
          "##...##",
          "##...##",
          ".#####.",
      ],
      "9": [
          ".#####.",
          "##...##",
          "##...##",
          ".######",
          ".....##",
          "....##.",
          ".####..",
      ],
  }
  templates = {}
  for ch, grid in raw.items():
    arr = np.array(
        [[1.0 if c == "#" else 0.0 for c in row] for row in grid], dtype=float
    )
    pil_g = Image.fromarray((arr * 255).astype(np.uint8)).resize(
        (14, 18), Image.Resampling.BILINEAR
    )
    templates[ch] = np.array(pil_g, dtype=float) / 255.0
  return templates


DIGIT_TEMPLATES = build_digit_templates()


def recognize_number_patch(gray_patch):
  """小さな数字領域から1〜2桁の整数を推定する。"""
  if gray_patch.size == 0:
    return None
  arr = np.array(gray_patch, dtype=float)
  thresh = np.mean([arr.min(), arr.max()])
  mask = arr < thresh
  if mask.sum() < 6:
    return None

  cols_has = mask.any(axis=0)
  rows_has = mask.any(axis=1)
  xs = np.where(cols_has)[0]
  ys = np.where(rows_has)[0]
  if len(xs) == 0 or len(ys) == 0:
    return None

  cropped = mask[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1].astype(float)
  v_proj = cropped.sum(axis=0)
  cw = cropped.shape[1]
  split_candidates = []
  if cw >= 12:
    mid_lo, mid_hi = int(cw * 0.35), int(cw * 0.65)
    min_idx = mid_lo + int(np.argmin(v_proj[mid_lo:mid_hi]))
    if v_proj[min_idx] <= max(1.0, cropped.shape[0] * 0.15):
      split_candidates = [cropped[:, :min_idx], cropped[:, min_idx:]]

  parts = split_candidates if split_candidates else [cropped]
  digits = []
  for part in parts:
    if part.size == 0 or part.sum() < 4:
      continue
    p_ys = np.where(part.any(axis=1))[0]
    p_xs = np.where(part.any(axis=0))[0]
    if len(p_ys) == 0 or len(p_xs) == 0:
      continue
    sub_d = part[p_ys[0] : p_ys[-1] + 1, p_xs[0] : p_xs[-1] + 1]
    resized = (
        np.array(
            Image.fromarray((sub_d * 255).astype(np.uint8)).resize(
                (14, 18), Image.Resampling.BILINEAR
            ),
            dtype=float,
        )
        / 255.0
    )

    best_d, best_score = None, -1.0
    for d_char, tmpl in DIGIT_TEMPLATES.items():
      denom = math.sqrt(
          float((resized**2).sum()) * float((tmpl**2).sum())
      )
      score = float((resized * tmpl).sum()) / denom if denom > 0 else 0.0
      if score > best_score:
        best_score = score
        best_d = d_char
    if best_d is not None and best_score >= 0.38:
      digits.append(best_d)

  if not digits:
    return None
  return int("".join(digits))


def detect_table_blocks_below_header(sub_arr):
  """
  表のヘッダー（「順位」「個体値」「攻」「防」「HP」などがある明るい見出し帯）を検出し、
  その『すぐ下』からデータ行を1〜複数表・1〜15行程度まで読み取る。
  """
  sh, sw = sub_arr.shape[:2]
  if sh == 0 or sw == 0:
    return [], None

  row_bright = (sub_arr > 185).mean(axis=1)
  active_y = np.where(row_bright > 0.35)[0]
  if len(active_y) < 8:
    return [], None

  y_top = max(0, int(active_y[0]) - 6)
  y_bot = min(sh, int(active_y[-1]) + 8)
  band = sub_arr[y_top:y_bot, :]
  bh, bw = band.shape[:2]

  col_bright = (band > 185).mean(axis=0) > 0.35
  blocks = []
  in_blk = False
  start_x = 0
  for x in range(bw):
    if col_bright[x] and not in_blk:
      in_blk = True
      start_x = x
    elif not col_bright[x] and in_blk:
      in_blk = False
      if x - start_x >= max(24, int(bw * 0.12)):
        blocks.append((start_x, x))
  if in_blk and (bw - start_x) >= max(24, int(bw * 0.12)):
    blocks.append((start_x, bw))

  if not blocks:
    blocks = [(0, bw)]

  parsed_blocks = []
  first_data_y = None

  for b_idx, (x1, x2) in enumerate(blocks):
    blk = band[:, x1:x2]
    b_w = blk.shape[1]
    b_bright = (blk > 185).mean(axis=1)
    b_rows = np.where(b_bright > 0.50)[0]
    if len(b_rows) < 4:
      continue

    groups = []
    cur_g = [int(b_rows[0])]
    for r_i in b_rows[1:]:
      if r_i <= cur_g[-1] + 2:
        cur_g.append(int(r_i))
      else:
        if len(cur_g) >= 5:
          groups.append(cur_g)
        cur_g = [int(r_i)]
    if len(cur_g) >= 5:
      groups.append(cur_g)

    if not groups:
      continue

    # ヘッダー行（「順位」「個体値」「攻・防・HP」がある見出し帯）の下から読み取る
    header_idx = 0
    for g_i, g_rows in enumerate(groups):
      g_top, g_bot = g_rows[0], g_rows[-1] + 1
      # 見出し行は文字密度が高めになりやすいので、最初の数行の中から見出し行を探す
      if g_i < min(3, len(groups) - 1):
        row_mask = blk[g_top:g_bot, :] < 170
        ink_ratio = float(row_mask.mean())
        if ink_ratio >= 0.08:
          header_idx = g_i

    data_groups = (
        groups[header_idx + 1 :] if len(groups) > header_idx + 1 else groups
    )
    if data_groups and first_data_y is None:
      first_data_y = y_top + data_groups[0][0]

    block_entries = []
    for r_idx, g_rows in enumerate(data_groups[:15]):
      r_top, r_bot = g_rows[0], g_rows[-1] + 1
      cell_row = blk[r_top:r_bot, :]
      rank_num = recognize_number_patch(
          cell_row[:, int(b_w * 0.02) : int(b_w * 0.17)]
      )
      atk_num = recognize_number_patch(
          cell_row[:, int(b_w * 0.20) : int(b_w * 0.30)]
      )
      def_num = recognize_number_patch(
          cell_row[:, int(b_w * 0.30) : int(b_w * 0.40)]
      )
      hp_num = recognize_number_patch(
          cell_row[:, int(b_w * 0.40) : int(b_w * 0.50)]
      )

      iv_tuple = None
      if (
          atk_num is not None
          and def_num is not None
          and hp_num is not None
          and 0 <= atk_num <= 15
          and 0 <= def_num <= 15
          and 0 <= hp_num <= 15
      ):
        iv_tuple = (atk_num, def_num, hp_num)

      disp_rank = (
          f"{rank_num}位" if rank_num is not None else f"{r_idx + 1}行目"
      )
      block_entries.append({
          "表": f"表{b_idx + 1}",
          "行": r_idx + 1,
          "順位": disp_rank,
          "rank_num": rank_num if rank_num is not None else (r_idx + 1),
          "iv": iv_tuple,
          "iv_disp": (
              f"{iv_tuple[0]}/{iv_tuple[1]}/{iv_tuple[2]}"
              if iv_tuple is not None
              else (
                  f"{atk_num if atk_num is not None else '?'}/"
                  f"{def_num if def_num is not None else '?'}/"
                  f"{hp_num if hp_num is not None else '?'}"
              )
          ),
      })

    if block_entries:
      parsed_blocks.append(block_entries)

  return parsed_blocks, first_data_y


@st.cache_data(ttl=3600)
def parse_ref_screenshot_detailed(img_bytes):
  """参考スクショの順位表エリアを拡大補正し、見出し行の下から個体値と順位を自動抽出する。"""
  orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
  enhanced = enhance_for_reading(orig)
  arr = np.array(enhanced)
  h, w = arr.shape[:2]

  crop_y1, crop_y2 = int(h * 0.16), int(h * 0.58)
  sub_arr = arr[crop_y1:crop_y2, :]
  blocks, first_data_y = detect_table_blocks_below_header(sub_arr)

  # 見出し行の下から始まるように拡大トリミングを調整
  start_y = (
      max(crop_y1, crop_y1 + first_data_y - 24)
      if first_data_y is not None
      else crop_y1
  )
  end_y = min(h, max(start_y + 120, int(h * 0.56)))
  table_crop = enhanced.crop((0, start_y, w, end_y))
  buf = io.BytesIO()
  table_crop.save(buf, format="PNG")
  crop_png_bytes = buf.getvalue()

  entries = []
  for blk_rows in blocks:
    entries.extend(blk_rows)

  return entries, crop_png_bytes, len(blocks)


def parse_manual_rank_entries(note_text):
  """例: '2/15/11: 表2 4位, 2/15/12: 表1 1位・表2 1位' を辞書化する。"""
  mapping = {}
  for line in (note_text or "").splitlines():
    for part in re.split(r"[,、\n]+", line):
      m = re.match(
          r"^\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})\s*[:：=＝]\s*(.+?)\s*$",
          part,
      )
      if m:
        a, d, h = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 0 <= a <= 15 and 0 <= d <= 15 and 0 <= h <= 15:
          mapping[(a, d, h)] = m.group(4).strip()
  return mapping


def compare_against_ref_entries(ref_entries, candidate_items, manual_rank_map):
  """自分のスクショや丸数字選択の個体値を、自動読み取り＆手動メモと照合する。"""
  comparison_rows = []
  for item in candidate_items:
    iv = item.get("iv")
    src_label = item.get("src", "-")
    if not iv:
      comparison_rows.append({
          "対象": src_label,
          "個体値": "未検出",
          "参考スクショ内の順位": "拡大画像で目視確認してください",
      })
      continue

    iv_str = f"{iv[0]}/{iv[1]}/{iv[2]}"
    exact_matches = [
        f"{ent['表']}：{ent['順位']}"
        for ent in ref_entries
        if ent.get("iv") == iv
    ]

    if iv in manual_rank_map:
      rank_result = manual_rank_map[iv]
    elif exact_matches:
      rank_result = f"自動検出：{' / '.join(exact_matches)}"
    elif ref_entries:
      rank_result = f"自動一致なし（抽出{len(ref_entries)}行・拡大表と照合）"
    else:
      rank_result = "表行を検出できませんでした（拡大表と照合）"

    comparison_rows.append({
        "対象": src_label,
        "個体値": iv_str,
        "参考スクショ内の順位": rank_result,
    })

  return comparison_rows


def render_ref_comparison_section(
    ref_files, my_files, cur_atk, cur_def, cur_hp, key_suffix="main"
):
  has_picked = cur_atk is not None or cur_def is not None or cur_hp is not None
  if not ref_files and not my_files and not has_picked:
    return

  st.markdown("#### 📊 参考スクショの順位表＆自分の個体値・スクショの比較")

  if ref_files:
    note_val = st.text_input(
        "順位の上書きメモ（自動読み取りがズレた時用・例: 2/15/11: 表2 4位）",
        value=st.session_state.ref_iv_rank_note,
        key=f"ref_iv_rank_note_{key_suffix}",
        placeholder="例: 2/15/11: 表2 4位, 2/15/12: 表1 1位",
    )
    st.session_state.ref_iv_rank_note = note_val

  manual_rank_map = parse_manual_rank_entries(st.session_state.ref_iv_rank_note)

  candidate_items = []
  if my_files:
    for f in my_files:
      candidate_items.append({
          "src": f"スクショ: {f.name}",
          "iv": extract_iv(Image.open(f)),
      })
  if has_picked:
    candidate_items.append({
        "src": "丸数字選択",
        "iv": (cur_atk, cur_def, cur_hp),
    })

  all_ref_entries = []
  ref_crops = []
  if ref_files:
    for rf in ref_files:
      ents, crop_bytes, blk_cnt = parse_ref_screenshot_detailed(rf.getvalue())
      all_ref_entries.extend(ents)
      ref_crops.append((rf.name, crop_bytes, blk_cnt))

  comp_rows = compare_against_ref_entries(
      all_ref_entries, candidate_items, manual_rank_map
  )
  if comp_rows:
    st.dataframe(
        pd.DataFrame(comp_rows), use_container_width=True, hide_index=True
    )

  if all_ref_entries:
    with st.expander(
        f"📋 自動読み取りした行一覧（計{len(all_ref_entries)}行・確認用）"
    ):
      parsed_table = [
          {
              "表": e["表"],
              "順位": e["順位"],
              "個体値(攻/防/HP)": e["iv_disp"],
          }
          for e in all_ref_entries
      ]
      st.dataframe(
          pd.DataFrame(parsed_table), use_container_width=True, hide_index=True
      )

  if ref_crops:
    for idx, (rf_name, crop_bytes, blk_cnt) in enumerate(ref_crops):
      left, right = st.columns([1.3, 1.0])
      with left:
        st.image(
            Image.open(io.BytesIO(crop_bytes)),
            caption=f"見出し下から拡大 #{idx + 1}: {rf_name}（検出{blk_cnt}表）",
            use_container_width=True,
        )
      with right:
        st.markdown("**見比べ対象（手持ち・選択）**")
        if has_picked:
          picked_iv = (
              cur_atk if cur_atk is not None else "?",
              cur_def if cur_def is not None else "?",
              cur_hp if cur_hp is not None else "?",
          )
          picked_tuple = (
              (cur_atk, cur_def, cur_hp)
              if (
                  cur_atk is not None
                  and cur_def is not None
                  and cur_hp is not None
              )
              else None
          )
          auto_m = [
              f"{ent['表']}：{ent['順位']}"
              for ent in all_ref_entries
              if ent.get("iv") == picked_tuple
          ]
          if picked_tuple in manual_rank_map:
            extra_txt = f" → {manual_rank_map[picked_tuple]}"
          elif auto_m:
            extra_txt = f" → 自動検出: {' / '.join(auto_m)}"
          else:
            extra_txt = ""
          st.info(
              f"選択個体値：**{picked_iv[0]}/{picked_iv[1]}/{picked_iv[2]}**{extra_txt}"
          )
        if my_files:
          for mf in my_files:
            m_pil = Image.open(mf)
            m_iv = extract_iv(m_pil)
            iv_txt = f"{m_iv[0]}/{m_iv[1]}/{m_iv[2]}" if m_iv else "未検出"
            m_auto = [
                f"{ent['表']}：{ent['順位']}"
                for ent in all_ref_entries
                if m_iv and ent.get("iv") == m_iv
            ]
            if m_iv in manual_rank_map:
              m_extra = f" → {manual_rank_map[m_iv]}"
            elif m_auto:
              m_extra = f" → 自動検出: {' / '.join(m_auto)}"
            else:
              m_extra = ""
            st.image(
                enhance_for_reading(m_pil),
                caption=f"{mf.name}（推定 {iv_txt}{m_extra}）",
                use_container_width=True,
            )
        elif not has_picked:
          st.caption(
              "丸数字を選ぶか自分のスクショを入れると、拡大画像と並べて見比べられます。"
          )
  elif my_files:
    cols = st.columns(2 if len(my_files) > 1 else 1)
    for i, mf in enumerate(my_files):
      with cols[i % len(cols)]:
        m_pil = Image.open(mf)
        m_iv = extract_iv(m_pil)
        iv_txt = f"{m_iv[0]}/{m_iv[1]}/{m_iv[2]}" if m_iv else "未検出"
        st.image(
            enhance_for_reading(m_pil),
            caption=f"{mf.name}（高精細・推定 {iv_txt}）",
            use_container_width=True,
        )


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
    "参考スクショ（順位表・厳選ラインなど・1枚〜複数OK）",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key=f"ref_files_{st.session_state.ref_gen}",
)
if ref_files:
  st.button(
      "🖼️ 参考スクショを消す",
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
    type=["png", "jpg", "jpeg"],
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
has_any_iv_touch = (
    cur_atk is not None or cur_def is not None or cur_hp is not None
)

if files or has_any_iv_touch:
  st.button(
      "🧹 クリア",
      on_click=reset_inputs,
      use_container_width=True,
  )

st.write("")

if st.button("一括判定する", type="primary", use_container_width=True):
  st.session_state.iv_atk = cur_atk
  st.session_state.iv_def = cur_def
  st.session_state.iv_hp = cur_hp
  sync_qp_from_state()

  if not url.startswith("http") and not ref_files:
    st.error("URLを入力するか、参考スクショを入れてください。")
  elif not files and not has_selected_iv and not ref_files:
    st.error("画像を入れるか、こうげき・ぼうぎょ・HPを0〜15で選んでください。")
  else:
    items = [
        {"src": f.name, "iv": extract_iv(Image.open(f))} for f in (files or [])
    ]
    if has_selected_iv:
      items.append({
          "src": "丸数字選択",
          "iv": (cur_atk, cur_def, cur_hp),
      })

    if url.startswith("http"):
      with st.spinner("解析中..."):
        try:
          ua = (
              "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)"
              " AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148"
              " Safari/604.1"
          )
          soup = BeautifulSoup(
              requests.get(url, headers={"User-Agent": ua}, timeout=15).content,
              "html.parser",
          )
          raw_n, p_name, cond, cap, max_pl = extract_info(soup, url)

          add_url_history(url, p_name)
          st.session_state.last_url = url.strip()

          post_st, pre_n, pre_st = find_stats(raw_n)
          rmap = parse_rank_table(soup)
          is_9db = "9db.jp" in url

          if not rmap and not is_9db and not post_st:
            st.warning("表が読み取れませんでした。")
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
              elif is_9db:
                res_9db = query_9db_single_iv(url, *iv)
                if res_9db:
                  pl_num = res_9db["pl"]
                  after_cp = (
                      f"{res_9db['cp']} (PL{pl_num:g})"
                      if pl_num is not None
                      else res_9db["cp"]
                  )
                  rank_disp = res_9db["rank_disp"]
              else:
                rows.append({
                    "元": it["src"],
                    "個体値": ivs,
                    "順位": "圏外",
                    "進化前上限": "-",
                    "進化後CP": "-",
                })
                continue

              if pre_st and pl_num is not None:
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
                    ps = f"CP {limit_cp}以上は超過"
                  else:
                    ps = f"超過なし(最大PL{max_pl:g})"
                else:
                  limit_cp = calc_cp(*pre_st, *iv, pl_num)
                  ps = f"CP {limit_cp}目安"
              else:
                ps = f"PL {pl_num}" if pl_num is not None else "-"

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
          st.error(f"エラー: {e}")

    render_ref_comparison_section(
        ref_files, files, cur_atk, cur_def, cur_hp, key_suffix="result"
    )

if (
    ref_files
    or files
    or cur_atk is not None
    or cur_def is not None
    or cur_hp is not None
):
  with st.expander("🔍 いつでも参考スクショの順位表＆自分の個体値を見比べる"):
    render_ref_comparison_section(
        ref_files, files, cur_atk, cur_def, cur_hp, key_suffix="expander"
    )
