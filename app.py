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

st.set_page_config(page_title="ポケGO URLチェッカー", layout="centered")

st.markdown(
    """
    <style>
      .stApp { background: #0f172a; color: #e2e8f0; }
      .iv-row {
        display: flex;
        justify-content: center;
        gap: 14px;
        margin: 8px 0 14px 0;
      }
      .iv-circle {
        width: 58px;
        height: 58px;
        border-radius: 999px;
        border: 2px solid #38bdf8;
        background: #1e293b;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        line-height: 1.1;
      }
      .iv-label { font-size: 10px; color: #94a3b8; }
      .iv-val { font-size: 19px; font-weight: 700; color: #f8fafc; }
      .hist-url {
        font-size: 12px;
        color: #94a3b8;
        word-break: break-all;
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
  # よくあるパターンからポケモン名っぽい部分を拾う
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
  label = (name or "").strip() or guess_pokemon_name_from_url(clean)
  history: list[dict[str, str]] = st.session_state.history
  # 同じURLは先頭に寄せつつ名前があれば更新
  existing_name = ""
  filtered = []
  for item in history:
    if item.get("url") == clean:
      existing_name = item.get("name", "")
    else:
      filtered.append(item)
  final_name = (
      label
      if (name and name.strip())
      else (existing_name if existing_name else label)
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
    target_iv: tuple[int, int, int],
    url_context: str = "",
    model: str = "gemini-2.5-flash",
) -> dict[str, Any]:
  atk, defense, sta = target_iv
  parts = _crop_compare_parts(image)
  contents: list[Any] = [(
      "ポケモンGOのPvP厳選表画像と個体値（攻/防/HP）を照合してください。"
      "赤枠の内外や左右の表も全行確認し、pokemon_name, found, side,"
      " rank_text, cp, hp, note をJSONで返してください。\n"
      f"個体値: {atk}/{defense}/{sta}\n参照URL: {url_context or 'なし'}"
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


if "history" not in st.session_state:
  st.session_state.history = load_history()
if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "last_tracked_url" not in st.session_state:
  st.session_state.last_tracked_url = ""
if "compare_result" not in st.session_state:
  st.session_state.compare_result = None


def on_url_change() -> None:
  current = st.session_state.url_input.strip()
  # 貼ったあとに消しても、直前に貼っていたURLを履歴に残す
  if st.session_state.last_tracked_url and not current:
    record_url_history(st.session_state.last_tracked_url)
  if current:
    record_url_history(current)
    st.session_state.last_tracked_url = current


st.title("ポケGO URLチェッカー")

# URL入力欄（消しても履歴に残る）
url_val = st.text_input(
    "URLを貼る",
    key="url_input",
    on_change=on_url_change,
    placeholder="https://...",
)

col_clear, col_check = st.columns(2)
if col_clear.button("URLを消す", use_container_width=True):
  if st.session_state.url_input.strip():
    record_url_history(st.session_state.url_input.strip())
  st.session_state.url_input = ""
  st.rerun()

if col_check.button("URLで答えを出す", type="primary", use_container_width=True):
  if url_val.strip():
    record_url_history(url_val.strip())
    st.success(f"URL判定: {url_val.strip()}")
  else:
    st.warning("URLを貼ってね。")

# 自分の答え（手書きの個体値＝丸で横並び）
c1, c2, c3 = st.columns(3)
atk_in = c1.number_input("攻", 0, 15, 0, 1)
def_in = c2.number_input("防", 0, 15, 15, 1)
sta_in = c3.number_input("HP", 0, 15, 15, 1)
target_iv = (int(atk_in), int(def_in), int(sta_in))

st.markdown(
    f"""
    <div class="iv-row">
      <div class="iv-circle"><span class="iv-label">攻</span><span class="iv-val">{atk_in}</span></div>
      <div class="iv-circle"><span class="iv-label">防</span><span class="iv-val">{def_in}</span></div>
      <div class="iv-circle"><span class="iv-label">HP</span><span class="iv-val">{sta_in}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 画像を選んで比べる時だけ Gemini
uploaded = st.file_uploader(
    "画像を選んで比べる（ここだけGemini）",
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
            url_context=url_val.strip(),
        )
      st.session_state.compare_result = comp
      detected_name = (comp.get("pokemon_name") or "").strip()
      if detected_name and st.session_state.history:
        # 直近の履歴のポケモン名を画像から取れた名前に更新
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

# 履歴（押すとURLが貼られる＋一括削除）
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
