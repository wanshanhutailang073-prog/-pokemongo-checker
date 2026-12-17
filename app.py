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


@st.cache_data(ttl=3600)
def build_ref_crop_bytes(img_bytes):
  orig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
  enhanced = enhance_for_reading(orig)
  h, w = np.array(enhanced).shape[:2]
  table_crop = enhanced.crop((0, int(h * 0.16), w, int(h * 0.55)))
  buf = io.BytesIO()
  table_crop.save(buf, format="PNG")
  return buf.getvalue()


def compare_against_ref_entries(candidate_items, manual_rank_map):
  """自分のスクショや丸数字選択の個体値を、参考スクショの順位メモ・比較対象と並べる。"""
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
    if iv in manual_rank_map:
      rank_result = manual_rank_map[iv]
    else:
      rank_result = "拡大表と照合（必要なら上の順位メモに入力）"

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
        "参考スクショの順位メモ（任意・例: 2/15/11: 表2 4位, 2/15/12: 表1 1位）",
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

  comp_rows = compare_against_ref_entries(candidate_items, manual_rank_map)
  if comp_rows:
    st.dataframe(
        pd.DataFrame(comp_rows), use_container_width=True, hide_index=True
    )

  if ref_files:
    for idx, rf in enumerate(ref_files):
      crop_bytes = build_ref_crop_bytes(rf.getvalue())
      left, right = st.columns([1.3, 1.0])
      with left:
        st.image(
            Image.open(io.BytesIO(crop_bytes)),
            caption=f"拡大トリミング #{idx + 1}: {rf.name}",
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
          extra_txt = (
              f" → {manual_rank_map[picked_tuple]}"
              if picked_tuple in manual_rank_map
              else ""
          )
          st.info(
              f"選択個体値：**{picked_iv[0]}/{picked_iv[1]}/{picked_iv[2]}**{extra_txt}"
          )
        if my_files:
          for mf in my_files:
            m_pil = Image.open(mf)
            m_iv = extract_iv(m_pil)
            iv_txt = f"{m_iv[0]}/{m_iv[1]}/{m_iv[2]}" if m_iv else "未検出"
            m_extra = (
                f" → {manual_rank_map[m_iv]}"
                if m_iv in manual_rank_map
                else ""
            )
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
