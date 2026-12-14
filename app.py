import math
import re
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
from PIL import Image
import requests
import streamlit as st

st.set_page_config(page_title="みんポケ一括チェッカー", layout="centered")

if "best_records" not in st.session_state:
  st.session_state.best_records = {}
if "url_input" not in st.session_state:
  st.session_state.url_input = ""
if "url_history" not in st.session_state:
  # [{"url": "https://...", "label": "マリルリ（スーパー）"}, ...]
  st.session_state.url_history = []
if "input_gen" not in st.session_state:
  st.session_state.input_gen = 0
if "last_url" not in st.session_state:
  st.session_state.last_url = ""


def reset_inputs():
  """スクショ画像と手書き入力を一括クリア"""
  st.session_state.input_gen += 1


def on_url_change():
  """URL入力欄が変更されたら画像と手書き入力もクリア"""
  new_url = st.session_state.url_input.strip()
  if new_url != st.session_state.last_url:
    st.session_state.last_url = new_url
    reset_inputs()


def clear_url():
  """URL欄の✕ボタン：URL・画像・手書き入力をすべてクリア"""
  st.session_state.url_input = ""
  st.session_state.last_url = ""
  reset_inputs()


def select_url_and_reset(target_url):
  """履歴や保存リストからURLをセットし、画像と手書き入力をクリア"""
  st.session_state.url_input = target_url
  st.session_state.last_url = target_url
  reset_inputs()


def add_url_history(u, label):
  """使ったURLとポケモン名を履歴の先頭に追加（重複は最新に更新）"""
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


def find_base(jp_name):
  cl = re.sub(
      r"^(メガ|シャドウ|ライト|アローラ|ガラル|ヒスイ|パルデア)",
      "",
      jp_name,
  ).strip()
  st_m, pr_m, jm, em, e2j = get_db()
  en = em.get(jm.get(cl, ""))
  if not en:
    return "", None
  visited = set()
  while en in pr_m and pr_m[en] in st_m and en not in visited:
    visited.add(en)
    en = pr_m[en]
  return (e2j.get(en, cl), st_m[en]) if en in st_m else ("", None)


def extract_info(soup, url):
  name, cond = "", ""
  for t in [
      soup.find("h1").get_text(strip=True) if soup.find("h1") else "",
      soup.title.get_text(strip=True) if soup.title else "",
  ]:
    if "の個体値" in t:
      name = t.split("の個体値")[0].strip()
      break
  if not name:
    sel = soup.find("select", {"id": "id"}) or soup.find(
        "select", {"name": "id"}
    )
    if sel and sel.find("option", selected=True):
      name = sel.find("option", selected=True).get_text(strip=True)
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
  rn = name or f"ID:{qs.get('id', ['不明'])[0]}"
  return rn, (f"{rn}（{lg}）" if lg else rn), cond, cap


def extract_iv(img):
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


st.title("みんポケ一括個体値チェッカー")

c1, c2 = st.columns([5, 1])
with c1:
  url = st.text_input(
      "URL",
      key="url_input",
      on_change=on_url_change,
      placeholder="みんポケのURLを貼り付け",
      label_visibility="collapsed",
  )
with c2:
  st.button("✕", on_click=clear_url, use_container_width=True)

# 使ったURLの履歴（ポケモン名で表示）
if st.session_state.url_history:
  hist_map = {item["url"]: item["label"] for item in st.session_state.url_history}
  hist_urls = [""] + [item["url"] for item in st.session_state.url_history]
  picked_url = st.selectbox(
      "🕒 使ったURLの履歴",
      options=hist_urls,
      format_func=lambda u: "履歴からポケモンを選ぶ..." if u == "" else hist_map.get(u, u),
      label_visibility="collapsed",
  )
  if picked_url and picked_url != st.session_state.url_input:
    select_url_and_reset(picked_url)
    st.rerun()

if url.startswith("http") and url in st.session_state.best_records:
  rec = st.session_state.best_records[url]
  st.success(
      f"🏆 【{rec['name']}】保存中ベスト：**{rec['rank']}位**（`{rec['iv']}`"
      f" / CP {rec['cp']}）"
  )

gen = st.session_state.input_gen
files = st.file_uploader(
    "スクショ画像（複数OK）",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key=f"files_{gen}",
)
raw_ivs = st.text_area(
    "手打ち入力（改行区切り）",
    height=70,
    placeholder="0 5 3\n9 8 14",
    key=f"raw_ivs_{gen}",
)

if files or raw_ivs.strip():
  st.button(
      "🧹 画像・手書き入力を一括クリア",
      on_click=reset_inputs,
      use_container_width=True,
  )

if st.button("一括判定する", type="primary", use_container_width=True):
  if not url.startswith("http"):
    st.error("URLを入力してください。")
  elif not files and not raw_ivs.strip():
    st.error("画像か個体値を入力してください。")
  else:
    items = [{"src": f.name, "iv": extract_iv(Image.open(f))} for f in (files or [])]
    for l in raw_ivs.splitlines():
      ns = list(map(int, re.findall(r"\d+", l)))
      if len(ns) >= 3:
        items.append({"src": "手入力", "iv": tuple(ns[:3])})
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
        raw_n, p_name, cond, cap = extract_info(soup, url)

        # ポケモン名付きで履歴に保存
        add_url_history(url, p_name)
        st.session_state.last_url = url.strip()

        pre_n, pre_st = find_base(raw_n)
        rmap = {}
        for tr in soup.find_all("tr"):
          tds = [td.get_text(strip=True) for td in tr.find_all("td")]
          if len(tds) >= 7 and tds[0].isdigit() and int(tds[0]) <= 200:
            k = (int(tds[1]), int(tds[2]), int(tds[3]))
            if k not in rmap:
              rmap[k] = {"r": int(tds[0]), "pl": tds[4], "cp": tds[5]}
        if not rmap:
          st.warning("表が読み取れませんでした。")
        else:
          st.subheader(f"🔍 {p_name}")
          if cond:
            st.caption(f"条件：{cond}")
          if cap and pre_st:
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
          prev = st.session_state.best_records.get(url)
          pr = prev["rank"] if prev else 999999
          cb, rows = None, []
          for it in items:
            iv = it["iv"]
            if not iv:
              rows.append({
                  "判定": "⚠️失敗",
                  "元": it["src"],
                  "個体値": "-",
                  "順位": "-",
                  "進化前上限": "-",
                  "進化後CP": "-",
                  "比較": "-",
              })
            elif iv in rmap:
              inf = rmap[iv]
              rn, ivs = inf["r"], f"{iv[0]}/{iv[1]}/{iv[2]}"
              pl_num = parse_pl(inf["pl"])
              if pre_st and pl_num is not None:
                limit_cp = calc_cp(*pre_st, *iv, pl_num)
                ps = f"CP {limit_cp}以上は超過"
              else:
                ps = f"PL {inf['pl']}"
              cp_s = (
                  "👑更新!"
                  if rn < pr
                  else (
                      "✨同率"
                      if rn == pr
                      else (f"{rn-pr}位下" if prev else "基準")
                  )
              )
              if cb is None or rn < cb["rank"]:
                cb = {
                    "name": p_name,
                    "condition": cond,
                    "rank": rn,
                    "iv": ivs,
                    "cp": inf["cp"],
                    "pl": ps,
                    "url": url,
                }
              rows.append({
                  "判定": "👑更新" if rn < pr else "✅合格",
                  "元": it["src"],
                  "個体値": ivs,
                  "順位": f"{rn}位",
                  "進化前上限": ps,
                  "進化後CP": inf["cp"],
                  "比較": cp_s,
              })
            else:
              rows.append({
                  "判定": "❌圏外",
                  "元": it["src"],
                  "個体値": f"{iv[0]}/{iv[1]}/{iv[2]}",
                  "順位": "-",
                  "進化前上限": "-",
                  "進化後CP": "-",
                  "比較": "-",
              })
          if cb and cb["rank"] < pr:
            st.session_state.best_records[url] = cb
            st.balloons()
            st.success(
                f"🎉 新記録！{cb['rank']}位（{cb['iv']} / {cb['pl']}）を保存！"
            )
          st.dataframe(
              pd.DataFrame(rows), use_container_width=True, hide_index=True
          )
      except Exception as e:
        st.error(f"エラー: {e}")

st.divider()
st.subheader("🏆 保存リスト＆CSV")
up_csv = st.file_uploader("📤 CSV復元", type=["csv"])
if up_csv and st.button("復元する", use_container_width=True):
  for _, r in pd.read_csv(up_csv).iterrows():
    u, rn = str(r["url"]), int(r["rank"])
    nm = str(r["name"])
    add_url_history(u, nm)
    if (
        u not in st.session_state.best_records
        or rn < st.session_state.best_records[u]["rank"]
    ):
      st.session_state.best_records[u] = {
          "name": nm,
          "condition": str(r.get("condition", "")),
          "rank": rn,
          "iv": str(r["iv"]),
          "cp": str(r["cp"]),
          "pl": str(r["pl"]),
          "url": u,
      }
  st.rerun()

if st.session_state.best_records:
  opts = {
      f"{v['name']}｜{v['rank']}位 ({v['iv']})": k
      for k, v in st.session_state.best_records.items()
  }
  st.dataframe(
      pd.DataFrame([
          {
              "ポケモン": v["name"],
              "順位": f"{v['rank']}位",
              "個体値": v["iv"],
              "進化後CP": v["cp"],
              "進化前上限": v["pl"],
          }
          for v in st.session_state.best_records.values()
      ]),
      use_container_width=True,
      hide_index=True,
  )
  st.download_button(
      "📥 CSV保存",
      pd.DataFrame(list(st.session_state.best_records.values()))
      .to_csv(index=False)
      .encode("utf-8-sig"),
      "pogo_iv.csv",
      "text/csv",
      use_container_width=True,
  )
  sel = st.selectbox("選択", list(opts.keys()), label_visibility="collapsed")
  b1, b2 = st.columns(2)
  with b1:
    st.button(
        "📋 URLセット",
        on_click=lambda: select_url_and_reset(opts[sel]),
        use_container_width=True,
    )
  with b2:
    if st.button("🗑️ 1件削除", use_container_width=True):
      del st.session_state.best_records[opts[sel]]
      st.rerun()
  if st.button("全削除", use_container_width=True):
    st.session_state.best_records = {}
    st.rerun()
