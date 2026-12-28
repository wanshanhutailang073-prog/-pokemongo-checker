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

st.set_page_config(page_title="ポケGO 個体値チェッカー", layout="centered")

st.markdown(
    """
    <style>
      .stApp { background: #f8fafc; color: #0f172a; }
      .iv-section-title {
        font-size: 14px;
        font-weight: 700;
        color: #1e293b;
        margin: 10px 0 4px 0;
      }
      .iv-picked {
        font-size: 13px;
        font-weight: 700;
        color: #be123c;
        margin-bottom: 6px;
      }
      /* 0〜15の横並び丸ボタン風 */
      div[data-testid="stHorizontalBlock"] button {
        border-radius: 999px !important;
        padding: 0.15rem 0 !important;
        min-height: 2.0rem !important;
        font-size: 0.82rem !important;
        font-weight: 700 !important;
      }
      .hist-url {
        font-size: 11px;
        color: #64748b;
        word-break: break-all;
        margin: -4px 0 8px 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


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


# --- Session State ---
if "history" not in st.session_state:
  st.session_state.history = load_history()
if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "last_tracked_url" not in st.session_state:
  st.session_state.last_tracked_url = ""
if "iv_atk" not in st.session_state:
  st.session_state.iv_atk = 0
if "iv_def" not in st.session_state:
  st.session_state.iv_def = 15
if "iv_sta" not in st.session_state:
  st.session_state.iv_sta = 15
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


def render_iv_row(label: str, state_key: str) -> int:
  current = st.session_state[state_key]
  st.markdown(
      f'<div class="iv-section-title">{label} <span'
      f' style="color:#e11d48;">● {current}</span></div>',
      unsafe_allow_html=True,
  )
  cols = st.columns(16, gap="small")
  for n in range(16):
    is_selected = current == n
    btn_type = "primary" if is_selected else "secondary"
    if cols[n].button(
        str(n), key=f"{state_key}_{n}", type=btn_type, use_container_width=True
    ):
      st.session_state[state_key] = n
      st.rerun()
  return st.session_state[state_key]


# --- URL入力 ---
url_val = st.text_input(
    "URL",
    key="url_input",
    on_change=on_url_change,
    placeholder="URLを貼る（消しても履歴に残る）",
)

u_col1, u_col2, u_col3 = st.columns(3)
if u_col1.button("クリア", use_container_width=True):
  if st.session_state.url_input.strip():
    record_url_history(st.session_state.url_input.strip())
  st.session_state.url_input = ""
  st.rerun()

if u_col2.button("URL判定", type="primary", use_container_width=True):
  if url_val.strip():
    record_url_history(url_val.strip())
    st.success(f"判定対象: {url_val.strip()}")
  else:
    st.warning("URLを貼ってね。")

if u_col3.button("個体値リセット", use_container_width=True):
  st.session_state.iv_atk = None
  st.session_state.iv_def = None
  st.session_state.iv_sta = None
  st.rerun()

# --- 最大レベル（2つまで選択可） ---
st.markdown(
    '<div class="iv-section-title">最大レベル（2つまで選択可）</div>',
    unsafe_allow_html=True,
)
lvl_cols = st.columns(4)
for idx, lvl in enumerate([40, 41, 50, 51]):
  active = lvl in st.session_state.max_levels
  if lvl_cols[idx].button(
      f"▶ {lvl}" if active else str(lvl),
      key=f"lvl_{lvl}",
      type="primary" if active else "secondary",
      use_container_width=True,
  ):
    cur = list(st.session_state.max_levels)
    if lvl in cur:
      cur.remove(lvl)
    else:
      if len(cur) >= 2:
        cur.pop(0)
      cur.append(lvl)
    st.session_state.max_levels = cur
    st.rerun()

# --- こうげき / ぼうぎょ / HP（0〜15 横並び丸ボタン） ---
atk_val = render_iv_row("こうげき", "iv_atk")
def_val = render_iv_row("ぼうぎょ", "iv_def")
sta_val = render_iv_row("HP", "iv_sta")
target_iv = (atk_val, def_val, sta_val)

st.markdown(
    f'<div class="iv-picked">選択中: {atk_val} / {def_val} / {sta_val}（最大Lv:'
    f' {", ".join(map(str, st.session_state.max_levels)) or "指定なし"}）</div>',
    unsafe_allow_html=True,
)

# --- 画像を選んで比べる（ここだけGemini） ---
uploaded = st.file_uploader(
    "画像を選んで比べる（Gemini照合）",
    type=["png", "jpg", "jpeg", "webp"],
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
            target_iv=target_iv,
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
        f"一致あり: {target_iv}（{comp.get('pokemon_name','')} / "
        f"{comp.get('side')} / 順位 {comp.get('rank_text')} / CP"
        f" {comp.get('cp')}）"
    )
  else:
    st.warning("画像内に該当する個体値は見つからなかったよ。")
  if comp.get("note"):
    st.caption(comp["note"])

st.divider()

# --- 履歴（押すとURLが貼られる＋一括削除） ---
h_left, h_right = st.columns([3, 1])
h_left.subheader("履歴")
if h_right.button("一括削除", use_container_width=True):
  st.session_state.history = []
  save_history([])
  st.rerun()

if not st.session_state.history:
  st.caption("履歴はないよ。")
else:
  for idx, item in enumerate(st.session_state.history):
    name = item.get("name", "名称未設定")
    url = item.get("url", "")
    t = item.get("time", "")
    if st.button(f"{name}  ({t})", key=f"hist_{idx}", use_container_width=True):
      st.session_state.url_input = url
      st.session_state.last_tracked_url = url
      st.rerun()
    st.markdown(f'<div class="hist-url">{url}</div>', unsafe_allow_html=True)
