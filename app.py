from datetime import datetime
import io
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse

from google import genai
from google.genai import types
from PIL import Image
import streamlit as st

DATA_FILE = Path("url_history.json")

st.set_page_config(page_title="個体値チェッカー", layout="centered")


def get_client() -> genai.Client | None:
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key and "GEMINI_API_KEY" in st.secrets:
    api_key = st.secrets["GEMINI_API_KEY"]
  if not api_key:
    return None
  return genai.Client(api_key=api_key)


def load_history() -> list[dict[str, str]]:
  if not DATA_FILE.exists():
    return []
  try:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []
  except Exception:
    return []


def save_history(history: list[dict[str, str]]) -> None:
  DATA_FILE.write_text(
      json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
  )


def guess_pokemon_name_from_url(url: str) -> str:
  raw = url.strip()
  if not raw:
    return "名称未設定"
  parsed = urlparse(raw)
  path = unquote(parsed.path or "")
  query = unquote(parsed.query or "")
  for m in re.finditer(r"[ぁ-んァ-ヶ一-龥A-Za-z0-9_-]{2,}", f"{path} {query}"):
    token = m.group(0)
    if token.lower() not in {
        "http",
        "https",
        "www",
        "pokemon",
        "pokemongo",
        "pvp",
        "iv",
        "rank",
        "html",
        "php",
    }:
      return token
  return parsed.netloc or "名称未設定"


def record_url_history(url: str, name: str | None = None) -> None:
  clean = url.strip()
  if not clean:
    return
  history: list[dict[str, str]] = st.session_state.history
  existing_name = ""
  filtered = []
  for item in history:
    if item.get("url") == clean:
      existing_name = item.get("name", "")
    else:
      filtered.append(item)
  guessed = guess_pokemon_name_from_url(clean)
  final_name = (
      name.strip()
      if (name and name.strip())
      else (existing_name if existing_name else guessed)
  )
  filtered.insert(
      0,
      {
          "name": final_name,
          "url": clean,
          "time": datetime.now().strftime("%H:%M"),
      },
  )
  st.session_state.history = filtered[:100]
  save_history(st.session_state.history)


def _crop_compare_parts(img: Image.Image) -> list[tuple[str, Image.Image]]:
  w, h = img.size
  parts: list[tuple[str, Image.Image]] = [("full", img)]
  if w >= h * 1.3:
    parts.append(("left", img.crop((0, 0, w // 2, h))))
    parts.append(("right", img.crop((w // 2, 0, w, h))))
  return parts


def _image_to_part(img: Image.Image) -> types.Part:
  buf = io.BytesIO()
  img.save(buf, format="PNG")
  return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")


def compare_iv_with_gemini(
    client: genai.Client,
    image: Image.Image,
    target_iv: tuple[int | None, int | None, int | None],
    max_levels: list[int],
    url_context: str = "",
    model: str = "gemini-2.5-flash",
) -> dict[str, Any]:
  atk, defense, sta = target_iv
  parts = _crop_compare_parts(image)
  contents: list[Any] = [(
      "ポケモンGOのPvP厳選表画像と、選択された個体値（こうげき/ぼうぎょ/HP）を照合してください。"
      "赤枠の内外や左右の表も全行確認し、pokemon_name, found, side,"
      " rank_text, cp, hp, note をJSONで返してください。\n"
      f"個体値: {atk}/{defense}/{sta}\n"
      f"最大レベル: {max_levels}\n"
      f"参照URL: {url_context or 'なし'}"
  )]
  for label, part_img in parts:
    contents.append(f"[{label}]")
    contents.append(_image_to_part(part_img))

  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "pokemon_name": types.Schema(type=types.Type.STRING),
          "found": types.Schema(type=types.Type.BOOLEAN),
          "side": types.Schema(type=types.Type.STRING),
          "rank_text": types.Schema(type=types.Type.STRING),
          "cp": types.Schema(type=types.Type.STRING),
          "hp": types.Schema(type=types.Type.STRING),
          "note": types.Schema(type=types.Type.STRING),
      },
      required=[
          "pokemon_name",
          "found",
          "side",
          "rank_text",
          "cp",
          "hp",
          "note",
      ],
  )
  res = client.models.generate_content(
      model=model,
      contents=contents,
      config=types.GenerateContentConfig(
          response_mime_type="application/json",
          response_schema=schema,
          temperature=0,
      ),
  )
  return json.loads(res.text or "{}")


# --- State ---
if "history" not in st.session_state:
  st.session_state.history = load_history()
if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "last_tracked_url" not in st.session_state:
  st.session_state.last_tracked_url = ""
if "iv_atk" not in st.session_state:
  st.session_state.iv_atk = None
if "iv_def" not in st.session_state:
  st.session_state.iv_def = None
if "iv_sta" not in st.session_state:
  st.session_state.iv_sta = None
if "max_levels" not in st.session_state:
  st.session_state.max_levels = [51]
if "compare_result" not in st.session_state:
  st.session_state.compare_result = None


def on_url_change() -> None:
  current = st.session_state.url_input.strip()
  if st.session_state.last_tracked_url and not current:
    record_url_history(st.session_state.last_tracked_url)
  if current:
    record_url_history(current)
    st.session_state.last_tracked_url = current


# --- 画像寄りの白系CSS ---
st.markdown(
    """
    <style>
      .stApp { background: #ffffff; color: #222222; }
      .block-container { max-width: 540px; padding-top: 1rem; }
      .box-btn {
        border: 1px solid #999999;
        background: #ffffff;
        color: #222222;
        text-align: center;
        padding: 8px 6px;
        font-weight: 700;
        font-size: 14px;
        margin-bottom: 8px;
      }
      .hdr-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin: 8px 0 4px 0;
        font-size: 14px;
      }
      .hdr-title { font-weight: 700; color: #222222; }
      .hdr-link { color: #1d6fa5; font-size: 13px; }
      .iv-label {
        font-size: 14px;
        font-weight: 700;
        color: #222222;
        margin: 10px 0 6px 0;
      }
      .iv-strip {
        display: flex;
        gap: 4px;
        overflow-x: auto;
        padding-bottom: 4px;
      }
      .iv-dot {
        flex: 0 0 28px;
        height: 28px;
        border-radius: 999px;
        background: #d97a7a;
        color: #ffffff;
        font-size: 13px;
        font-weight: 700;
        display: inline-flex;
        align-items: center;
        justify-content: center;
      }
      .iv-dot.selected {
        background: #b91c1c;
        outline: 2px solid #111827;
      }
      .lvl-bar {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        border: 1px solid #999999;
        margin-bottom: 10px;
      }
      .lvl-cell {
        text-align: center;
        padding: 8px 0;
        font-size: 14px;
        border-right: 1px solid #999999;
        color: #333333;
        background: #ffffff;
      }
      .lvl-cell:last-child { border-right: none; }
      .lvl-cell.active {
        background: #5a5a5a;
        color: #ffffff;
        font-weight: 700;
      }
      .log-strip {
        display: flex;
        gap: 6px;
        border: 1px solid #cccccc;
        padding: 6px;
        overflow-x: auto;
        background: #fafafa;
      }
      .log-chip {
        flex: 0 0 auto;
        border: 1px solid #bbbbbb;
        background: #ffffff;
        padding: 4px 8px;
        font-size: 12px;
        font-weight: 700;
        color: #222222;
      }
      .url-note {
        font-size: 11px;
        color: #666666;
        word-break: break-all;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# 使い方バー（見た目再現）
st.markdown('<div class="box-btn">使い方 ∨</div>', unsafe_allow_html=True)

# ポケモン / クリア  ＆  ログ / 過去全件
top_l, top_r = st.columns([1.15, 1.0], gap="small")

with top_l:
  st.markdown(
      '<div class="hdr-row"><span class="hdr-title">ポケモン'
      ' (URL)</span><span class="hdr-link">クリア</span></div>',
      unsafe_allow_html=True,
  )
  url_val = st.text_input(
      "URL",
      key="url_input",
      label_visibility="collapsed",
      on_change=on_url_change,
      placeholder="URLを貼る",
  )
  c_clr, c_chk = st.columns(2, gap="small")
  if c_clr.button("クリア", use_container_width=True):
    if st.session_state.url_input.strip():
      record_url_history(st.session_state.url_input.strip())
    st.session_state.url_input = ""
    st.rerun()
  if c_chk.button("判定", type="primary", use_container_width=True):
    if url_val.strip():
      record_url_history(url_val.strip())
      st.success(f"対象URL: {url_val.strip()}")

with top_r:
  st.markdown(
      '<div class="hdr-row"><span class="hdr-title">ログ</span><span'
      ' class="hdr-link">過去全件</span></div>',
      unsafe_allow_html=True,
  )
  if st.session_state.history:
    chips = "".join(
        f'<span class="log-chip">{item.get("name","")}</span>'
        for item in st.session_state.history[:6]
    )
    st.markdown(f'<div class="log-strip">{chips}</div>', unsafe_allow_html=True)
  else:
    st.markdown(
        '<div class="log-strip"><span class="url-note">なし</span></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="box-btn">厳選用検索コードの取得 ∨</div>', unsafe_allow_html=True
)

# 最大レベル（2つまで選択可）
st.markdown(
    '<div class="iv-label">最大レベル(2つまで選択可)</div>',
    unsafe_allow_html=True,
)
lvl_html = "".join(
    f'<div class="lvl-cell {"active" if lvl in st.session_state.max_levels else ""}">'
    f'{"▶ " if lvl in st.session_state.max_levels else ""}{lvl}</div>'
    for lvl in [40, 41, 50, 51]
)
st.markdown(f'<div class="lvl-bar">{lvl_html}</div>', unsafe_allow_html=True)
lvl_cols = st.columns(4, gap="small")
for i, lvl in enumerate([40, 41, 50, 51]):
  if lvl_cols[i].button(str(lvl), key=f"lvl_btn_{lvl}", use_container_width=True):
    cur = list(st.session_state.max_levels)
    if lvl in cur:
      cur.remove(lvl)
    else:
      if len(cur) >= 2:
        cur.pop(0)
      cur.append(lvl)
    st.session_state.max_levels = cur
    st.rerun()

st.markdown('<div class="box-btn">表示オプション ∨</div>', unsafe_allow_html=True)


def render_red_dots(label: str, state_key: str) -> int | None:
  selected = st.session_state[state_key]
  st.markdown(f'<div class="iv-label">{label}</div>', unsafe_allow_html=True)
  dots = "".join(
      f'<span class="iv-dot {"selected" if selected == n else ""}">{n}</span>'
      for n in range(16)
  )
  st.markdown(f'<div class="iv-strip">{dots}</div>', unsafe_allow_html=True)
  # 実際のタップ用（コンパクトに2行8列で押しやすく）
  r1 = st.columns(8, gap="small")
  for n in range(8):
    if r1[n].button(str(n), key=f"{state_key}_{n}", use_container_width=True):
      st.session_state[state_key] = None if selected == n else n
      st.rerun()
  r2 = st.columns(8, gap="small")
  for n in range(8, 16):
    if r2[n - 8].button(
        str(n), key=f"{state_key}_{n}", use_container_width=True
    ):
      st.session_state[state_key] = None if selected == n else n
      st.rerun()
  return st.session_state[state_key]


atk_val = render_red_dots("こうげき", "iv_atk")
def_val = render_red_dots("ぼうぎょ", "iv_def")
sta_val = render_red_dots("HP", "iv_sta")

# 画像を選んで比べる（ここだけGemini）
uploaded = st.file_uploader(
    "画像を選んで比べる（Gemini）", type=["png", "jpg", "jpeg", "webp"]
)
if uploaded is not None:
  pil_img = Image.open(uploaded).convert("RGB")
  st.image(pil_img, use_container_width=True)
  if st.button("画像と比べる", use_container_width=True):
    client = get_client()
    if client is None:
      st.error("GEMINI_API_KEY を設定してね。")
    else:
      with st.spinner("Geminiで照合中..."):
        comp = compare_iv_with_gemini(
            client=client,
            image=pil_img,
            target_iv=(atk_val, def_val, sta_val),
            max_levels=st.session_state.max_levels,
            url_context=url_val.strip(),
        )
      st.session_state.compare_result = comp
      detected_name = (comp.get("pokemon_name") or "").strip()
      if detected_name and st.session_state.history:
        if url_val.strip():
          record_url_history(url_val.strip(), name=detected_name)
        else:
          st.session_state.history[0]["name"] = detected_name
          save_history(st.session_state.history)

comp = st.session_state.compare_result
if comp is not None:
  if comp.get("found"):
    st.success(
        f"一致あり: ({atk_val}, {def_val}, {sta_val}) /"
        f" {comp.get('pokemon_name','')} / {comp.get('side')} / 順位"
        f" {comp.get('rank_text')} / CP {comp.get('cp')}"
    )
  else:
    st.warning("画像内に該当する個体値は見つからなかったよ。")
  if comp.get("note"):
    st.caption(comp["note"])

# 履歴一覧（押すとURLが貼られる＋一括削除）
h_l, h_r = st.columns([3, 1])
h_l.markdown("**履歴（タップでURLを貼る）**")
if h_r.button("一括削除", use_container_width=True):
  st.session_state.history = []
  save_history([])
  st.rerun()

for idx, item in enumerate(st.session_state.history):
  name = item.get("name", "名称未設定")
  url = item.get("url", "")
  if st.button(name, key=f"hist_pick_{idx}", use_container_width=True):
    st.session_state.url_input = url
    st.session_state.last_tracked_url = url
    st.rerun()
  st.markdown(f'<div class="url-note">{url}</div>', unsafe_allow_html=True)
