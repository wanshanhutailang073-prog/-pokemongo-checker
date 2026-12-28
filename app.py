import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image
import streamlit as st

DATA_FILE = Path("saved_pokemon.json")

st.set_page_config(page_title="ポケGO 個体値チェッカー", layout="centered")

# 元のCSSがある場合はこの中だけを差し替え
st.markdown(
    """
    <style>
      .stApp { background: #0f172a; color: #e2e8f0; }
      .card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
      .badge {
        display: inline-block;
        background: #2563eb;
        color: #fff;
        font-size: 12px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 999px;
        margin-right: 6px;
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


def load_saved_db() -> dict[str, Any]:
  if not DATA_FILE.exists():
    return {"items": {}, "history": []}
  try:
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))
  except Exception:
    return {"items": {}, "history": []}


def save_saved_db(db: dict[str, Any]) -> None:
  DATA_FILE.write_text(
      json.dumps(db, ensure_ascii=False, indent=2), encoding="utf-8"
  )


def auto_title(iv: tuple[int, int, int], rank_text: str = "") -> str:
  atk, defense, sta = iv
  tags: list[str] = []
  if (atk, defense, sta) == (15, 15, 15):
    tags.append("理想100")
  if atk <= 1 and defense >= 14 and sta >= 14:
    tags.append("PvP超厳選")
  if defense == 15 and sta == 15:
    tags.append("高耐久")
  if rank_text:
    tags.append(f"順位:{rank_text}")
  return " / ".join(tags) if tags else "通常個体"


# --- 既存のURLベース判定ロジック（ここに元の計算式があれば移植） ---
def evaluate_from_url(url: str, iv: tuple[int, int, int]) -> dict[str, str]:
  clean_url = url.strip()
  if not clean_url:
    return {"status": "未入力", "rank_text": "", "note": "URLを貼ってください。"}
  # 元のURL照合・計算処理がある場合はここへ繋ぐ
  return {
      "status": "URL確認完了",
      "rank_text": "",
      "note": f"対象URL: {clean_url} / 個体値: {iv[0]}-{iv[1]}-{iv[2]}",
  }


# --- 画像を選んで比べる時だけ使う Gemini 照合 ---
def _crop_compare_parts(img: Image.Image) -> list[tuple[str, Image.Image]]:
  w, h = img.size
  parts: list[tuple[str, Image.Image]] = [("full", img)]
  if w >= h * 1.3:
    parts.append(("left", img.crop((0, 0, w // 2, h))))
    parts.append(("right", img.crop((w // 2, 0, w, h))))
  return parts


def _image_to_part(img: Image.Image) -> types.Part:
  buf = io.BytesIO()
  # シャープネスや縮小をかけず、数字潰れを防ぐ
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
      "ポケモンGOのPvP厳選表画像と、比較したい個体値（攻/防/HP）を照合してください。"
      "赤枠の内外や強調の有無に関係なく、左右の表も含めて全行を確認してください。\n"
      f"比較したい個体値: {atk} / {defense} / {sta}\n"
      f"参照URL: {url_context or 'なし'}\n"
      "JSONで found, side, rank_text, cp, hp, note を返してください。"
  )]
  for label, part_img in parts:
    contents.append(f"[{label}]")
    contents.append(_image_to_part(part_img))

  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "found": types.Schema(type=types.Type.BOOLEAN),
          "side": types.Schema(type=types.Type.STRING),
          "rank_text": types.Schema(type=types.Type.STRING),
          "cp": types.Schema(type=types.Type.STRING),
          "hp": types.Schema(type=types.Type.STRING),
          "note": types.Schema(type=types.Type.STRING),
      },
      required=["found", "side", "rank_text", "cp", "hp", "note"],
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


if "db" not in st.session_state:
  st.session_state.db = load_saved_db()
if "last_rank" not in st.session_state:
  st.session_state.last_rank = ""
if "compare_result" not in st.session_state:
  st.session_state.compare_result = None

db = st.session_state.db

st.title("ポケGO 個体値チェッカー")

tab_main, tab_saved, tab_history = st.tabs(["URL判定 / 画像比較", "保存済み", "履歴"])

with tab_main:
  pokemon_name = st.text_input("ポケモン名", placeholder="例: メガヤミラミ")
  url_input = st.text_input("URLを貼る", placeholder="https://...")

  if url_input.strip():
    dup_names = [
        name
        for name, item in db["items"].items()
        if item.get("url") == url_input.strip()
    ]
    if dup_names:
      st.info(f"同じURLの保存済みデータあり: {', '.join(dup_names)}")

  c1, c2, c3 = st.columns(3)
  atk_in = c1.number_input("攻撃", 0, 15, 0, 1)
  def_in = c2.number_input("防御", 0, 15, 15, 1)
  sta_in = c3.number_input("HP", 0, 15, 15, 1)
  target_iv = (int(atk_in), int(def_in), int(sta_in))

  # 1. URLから答えを出す（Gemini不使用）
  if st.button("URLで答えを出す", type="primary"):
    res = evaluate_from_url(url_input, target_iv)
    st.session_state.last_rank = res.get("rank_text", "")
    st.success(f"{res['status']}: {res['note']}")

  st.divider()

  # 2. 画像を選んで比べる時だけ Gemini で読み取る
  uploaded = st.file_uploader(
      "画像を選んで比べる（ここだけGemini使用）",
      type=["png", "jpg", "jpeg", "webp"],
  )
  if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    st.image(pil_img, use_container_width=True)

    if st.button("この画像と比べる（Gemini）"):
      client = get_client()
      if client is None:
        st.error("GEMINI_API_KEY が見つかりません（Secrets か環境変数を確認）。")
      else:
        with st.spinner("画像をGeminiで照合中..."):
          comp = compare_iv_with_gemini(
              client=client,
              image=pil_img,
              target_iv=target_iv,
              url_context=url_input.strip(),
          )
        st.session_state.compare_result = comp
        if comp.get("found") and comp.get("rank_text"):
          st.session_state.last_rank = str(comp["rank_text"])

  comp = st.session_state.compare_result
  if comp is not None:
    if comp.get("found"):
      st.success(
          f"画像に一致あり: {target_iv}（{comp.get('side')} / "
          f"順位 {comp.get('rank_text')} / CP {comp.get('cp')} / HP {comp.get('hp')}）"
      )
    else:
      st.warning("画像内に該当する個体値は見つかりませんでした。")
    if comp.get("note"):
      st.caption(comp["note"])

  title = auto_title(target_iv, st.session_state.last_rank)
  st.markdown(
      f'<div class="card"><span class="badge">自動称号</span>{title}</div>',
      unsafe_allow_html=True,
  )

  col_save, col_hist = st.columns(2)
  if col_save.button("ポケモン名で保存", use_container_width=True):
    name = pokemon_name.strip() or "名称未設定"
    entry = {
        "name": name,
        "url": url_input.strip(),
        "iv": list(target_iv),
        "rank": st.session_state.last_rank,
        "title": title,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    db["items"][name] = entry
    db["history"].insert(0, entry)
    db["history"] = db["history"][:100]
    save_saved_db(db)
    st.success(f"「{name}」を保存しました。")

  if col_hist.button("履歴に追加", use_container_width=True):
    entry = {
        "name": pokemon_name.strip() or "名称未設定",
        "url": url_input.strip(),
        "iv": list(target_iv),
        "rank": st.session_state.last_rank,
        "title": title,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    db["history"].insert(0, entry)
    db["history"] = db["history"][:100]
    save_saved_db(db)
    st.success("履歴に追加しました。")

with tab_saved:
  if not db["items"]:
    st.caption("保存済みデータはありません。")
  for name, item in db["items"].items():
    st.markdown(
        f'<div class="card"><b>{name}</b> <span class="badge">{item.get("title","")}</span><br>'
        f'個体値: {item.get("iv")} / 更新: {item.get("updated_at","")}<br>'
        f'{item.get("url","")}</div>',
        unsafe_allow_html=True,
    )

with tab_history:
  if not db["history"]:
    st.caption("履歴はありません。")
  for item in db["history"]:
    st.markdown(
        f'<div class="card"><b>{item.get("name","")}</b> — {item.get("title","")}<br>'
        f'個体値: {item.get("iv")} / {item.get("updated_at","")}<br>'
        f'{item.get("url","")}</div>',
        unsafe_allow_html=True,
    )
