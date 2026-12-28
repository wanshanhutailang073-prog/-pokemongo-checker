import io, json, math, re
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageEnhance, ImageFilter
import streamlit as st
import streamlit.components.v1 as components
from google import genai

st.set_page_config(page_title="個体値一括チェッカー", layout="centered")

st.markdown("""
<style>
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 2.2rem;
    padding-left: 0.65rem;
    padding-right: 0.65rem;
}
div[data-testid="stRadio"] > div { flex-direction: row; gap: 0.4rem; }
div[data-testid="stRadio"] > div > label {
    flex: 1; justify-content: center;
    border: 1px solid rgba(150,150,150,0.45);
    border-radius: 999px; padding: 0.35rem 0.6rem; margin: 0;
}
</style>
""", unsafe_allow_html=True)

for k, v in [
    ("view_mode", "個体値チェッカー"), ("url_input", ""), ("url_history", []),
    ("input_gen", 0), ("ref_gen", 0), ("last_url", ""), ("history_picker", ""),
    ("saved_ivs", []), ("best_iv_record", None), ("confirm_delete_best", False),
]:
    if k not in st.session_state:
        st.session_state[k] = v

qp = st.query_params
for k, sk in [("atk", "iv_atk"), ("def", "iv_def"), ("hp", "iv_hp")]:
    if sk not in st.session_state:
        st.session_state[sk] = int(qp[k]) if (k in qp and qp[k].isdigit() and 0 <= int(qp[k]) <= 15) else None

def sync_qp_from_state():
    for k, sk in [("atk", "iv_atk"), ("def", "iv_def"), ("hp", "iv_hp")]:
        v = st.session_state.get(sk)
        if v is not None: st.query_params[k] = str(v)
        elif k in st.query_params: del st.query_params[k]

def reset_current_selection():
    st.session_state.input_gen += 1
    st.session_state.iv_atk = st.session_state.iv_def = st.session_state.iv_hp = None
    for k in ("atk", "def", "hp"):
        if k in st.query_params: del st.query_params[k]

def clear_ref_shots():
    st.session_state.ref_gen += 1

def reset_all_inputs():
    reset_current_selection()
    clear_ref_shots()
    st.session_state.saved_ivs = []
    st.session_state.best_iv_record = None
    st.session_state.confirm_delete_best = False

def apply_history_url(picked):
    picked = (picked or "").strip()
    if picked and picked != st.session_state.url_input:
        st.session_state.url_input = picked
        st.session_state.last_url = picked
        reset_current_selection()
    st.session_state.history_picker = ""

def on_url_change():
    u = st.session_state.url_input.strip()
    if u != st.session_state.last_url:
        st.session_state.last_url = u
        reset_current_selection()

def clear_url():
    st.session_state.url_input = ""
    st.session_state.last_url = ""
    reset_current_selection()

def on_history_pick():
    apply_history_url(st.session_state.get("history_picker", ""))

def add_url_history(u, label):
    u = u.strip()
    if not u.startswith("http"): return
    disp = label.strip() if label and label.strip() else u
    hist = [x for x in st.session_state.url_history if x["url"] != u]
    hist.insert(0, {"url": u, "label": disp})
    st.session_state.url_history = hist[:25]

def save_iv_tuple(iv_tuple):
    if not iv_tuple or len(iv_tuple) != 3: return
    tup = tuple(int(x) for x in iv_tuple)
    if tup not in st.session_state.saved_ivs:
        st.session_state.saved_ivs.append(tup)

def consider_best_iv(iv_str, rank_str, source_label, where_label):
    m = re.fullmatch(r"\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})\s*", str(iv_str or ""))
    if not m: return
    tup = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if not all(0 <= x <= 15 for x in tup): return
    rm = re.search(r"(\d+)\s*位", str(rank_str or "")) or re.search(r"(\d+)", str(rank_str or ""))
    if not rm or int(rm.group(1)) <= 0: return
    r_num = int(rm.group(1))
    cur = st.session_state.best_iv_record
    if cur is None or r_num < cur["rank_num"]:
        st.session_state.best_iv_record = {
            "iv_tuple": tup, "iv_str": f"{tup[0]}/{tup[1]}/{tup[2]}",
            "rank_num": r_num, "rank_str": f"{r_num}位",
            "source": source_label, "where": where_label,
        }
        st.session_state.confirm_delete_best = False

def render_best_iv_card(key_prefix, show_save_button=True):
    b = st.session_state.best_iv_record
    if not b: return
    c1, c2 = st.columns([7, 1], vertical_alignment="center")
    with c1:
        st.info(f"🏆 **最高順位記録**：**{b['iv_str']}**（**{b['rank_str']}** / {b['source']}・{b['where']}）")
    with c2:
        if st.button("🗑️", key=f"{key_prefix}_best_trash", use_container_width=True):
            st.session_state.confirm_delete_best = True
            st.rerun()
    if st.session_state.confirm_delete_best:
        st.warning(f"最高順位（{b['iv_str']}・{b['rank_str']}）を消しますか？")
        y, n = st.columns(2)
        if y.button("はい、消す", key=f"{key_prefix}_yes", type="primary", use_container_width=True):
            st.session_state.best_iv_record = None
            st.session_state.confirm_delete_best = False
            st.rerun()
        if n.button("キャンセル", key=f"{key_prefix}_no", use_container_width=True):
            st.session_state.confirm_delete_best = False
            st.rerun()
    if show_save_button and st.button("📌 保存リストに追加", key=f"{key_prefix}_save", use_container_width=True):
        save_iv_tuple(b["iv_tuple"])
        st.rerun()

CPM = {1:.094,5:.27358,10:.4225,15:.51739,20:.5974,25:.66793,30:.7317,35:.76156,40:.7903,45:.8153,50:.8403,55:.8653}
def get_cpm(pl):
    if pl in CPM: return CPM[pl]
    ks = sorted(CPM)
    for i in range(len(ks)-1):
        if ks[i] <= pl <= ks[i+1]:
            p1,p2,c1,c2 = ks[i],ks[i+1],CPM[ks[i]],CPM[ks[i+1]]
            return math.sqrt(c1*c1+(c2*c2-c1*c1)*(pl-p1)/(p2-p1))
    return .7903

def calc_cp(ba,bd,bh,ia,id_,ih,pl):
    return max(10, int(math.floor((ba+ia)*math.sqrt(bd+id_)*math.sqrt(bh+ih)*(get_cpm(pl)**2)/10)))

def calc_pre_evo_limit_text(post_st, pre_n, pre_st, iv, cap, max_pl=50.0):
    if not pre_st or not iv: return "-"
    if cap and post_st:
        p = 1.0
        while p <= 51.0:
            if calc_cp(*post_st, *iv, p) > cap:
                return f"{pre_n or '進化前'}：CP {calc_cp(*pre_st, *iv, p)}以上は超過"
            p = round(p + 0.5, 1)
        return f"{pre_n or '進化前'}：超過なし(最大PL{max_pl:g})"
    return f"{pre_n or '進化前'}：PL{max_pl:g}時CP {calc_cp(*pre_st, *iv, max_pl)}目安"

def parse_pl(v):
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return float(m.group()) if m else None

@st.cache_data(ttl=86400)
def get_db():
    try:
        sr = requests.get("https://pogoapi.net/api/v1/pokemon_stats.json", timeout=8).json()
        er = requests.get("https://pogoapi.net/api/v1/pokemon_evolutions.json", timeout=8).json()
        jt = requests.get("https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/pokemon_species_names.csv", timeout=8).text
        st_m = {x["pokemon_name"]: (x["base_attack"], x["base_defense"], x["base_stamina"]) for x in sr if x.get("form") == "Normal"}
        pr_m = {ev["pokemon_name"]: it["pokemon_name"] for it in er for ev in it.get("evolutions", []) if ev.get("pokemon_name")}
        em, jm = {}, {}
        for l in jt.splitlines()[1:]:
            p = l.split(",")
            if len(p) >= 3:
                if p[1] == "9": em[p[0]] = p[2]
                elif p[1] == "11": jm[p[2]] = p[0]
        return st_m, pr_m, jm, em, {em[s]: j for j, s in jm.items() if s in em}
    except Exception:
        return {}, {}, {}, {}, {}

def find_stats(jp_name):
    cl = re.sub(r"^(メガ|シャドウ|ライト|アローラ|ガラル|ヒスイ|パルデア)", "", jp_name or "").strip()
    st_m, pr_m, jm, em, e2j = get_db()
    en = em.get(jm.get(cl, ""))
    if not en: return None, "", None
    post_st, base_en, vis = st_m.get(en), en, set()
    while base_en in pr_m and pr_m[base_en] in st_m and base_en not in vis:
        vis.add(base_en); base_en = pr_m[base_en]
    return post_st, (e2j.get(base_en, cl) if base_en in st_m else ""), st_m.get(base_en)

def extract_info(soup, url):
    name = cond = ""
    for tag in [soup.find("h1"), soup.find("h2"), soup.title]:
        if not tag: continue
        t = tag.get_text(" ", strip=True)
        if "の個体値" in t: name = t.split("の個体値")[0].strip(); break
        m = re.search(r"([^\s（(【]+)\s*[（(](?:スーパー|ハイパー|マスター|リトル)", t)
        if m: name = m.group(1).strip(); break
    mc = re.search(r"(【(?:与ダメ|被ダメ)条件】[^\n]+)", soup.get_text("\n", strip=True))
    if mc: cond = mc.group(1).strip()
    qs = parse_qs(urlparse(url).query)
    lc = qs.get("lg", [""])[0]
    lg = {"1":"スーパー","2":"ハイパー","3":"マスター","0":"リトル"}.get(lc, "")
    cap = {"1":1500,"2":2500,"0":500}.get(lc, None)
    max_pl = parse_pl(qs.get("maxpl", ["50"])[0]) or 50.0
    rn = name or f"ID:{qs.get('id', ['不明'])[0]}"
    return rn, (f"{rn}（{lg}）" if lg else rn), cond, cap, max_pl

def parse_rank_table(soup):
    rmap = {}
    for tr in soup.find_all("tr"):
        tds = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if len(tds) < 6 or not re.fullmatch(r"\d+\s*位?", tds[0]): continue
        if not (tds[1].isdigit() and tds[2].isdigit() and tds[3].isdigit()): continue
        k = (int(tds[1]), int(tds[2]), int(tds[3]))
        if all(0 <= x <= 15 for x in k) and k not in rmap:
            rmap[k] = {"r": int(re.search(r"\d+", tds[0]).group()), "pl": tds[4], "cp": tds[5]}
    return rmap

@st.cache_data(ttl=3600)
def query_9db_single_iv(base_url, ia, id_, ih):
    parsed = urlparse(base_url)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs.update({"atk":[str(ia)],"def":[str(id_)],"hp":[str(ih)]})
    target_url = urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))
    soup = BeautifulSoup(requests.get(target_url, headers={"User-Agent":"Mozilla/5.0"}, timeout=10).content, "html.parser")
    iv_str = f"{ia}/{id_}/{ih}"
    for tr in soup.find_all("tr"):
        tds = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        if len(tds) >= 4 and tds[0].replace(" ", "") == iv_str:
            mpl = re.search(r"PL\s*(\d+(?:\.\d+)?)", tds[1])
            mcp = re.search(r"CP\s*(\d+)", tds[1])
            return {"rank_disp": tds[3], "pl": float(mpl.group(1)) if mpl else None, "cp": f"CP{mcp.group(1)}" if mcp else tds[1]}
    return None

def extract_iv_fallback(img):
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    card = arr[int(h*.65):int(h*.88), int(w*.08):int(w*.52)]
    r, g, b = card[:,:,0].astype(int), card[:,:,1].astype(int), card[:,:,2].astype(int)
    gauge = (r > 205) & ((r - b) > 65) & (g > 70) & (g < 190)
    ch, cw = card.shape[:2]
    gx1, gx2 = int(cw*.08), int(cw*.88)
    w_rows = np.where(((r > 235) & (g > 235) & (b > 235)).mean(axis=1) > .5)[0]
    if len(w_rows) < 20: return None
    top_y, ch_r = w_rows[0], w_rows[-1] - w_rows[0]
    ivs = []
    for br in (.31, .58, .85):
        yc = int(top_y + ch_r * br)
        xs = np.where(gauge[max(0,yc-2):min(ch,yc+3), gx1:gx2].any(axis=0))[0]
        ivs.append(0 if (len(xs)==0 or xs[0]>(gx2-gx1)*.15) else max(0, min(15, int(round((xs[-1]/(gx2-gx1))*15)))))
    return tuple(ivs)

def get_gemini_api_key():
    try: return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception: return ""

def pil_to_jpeg_bytes(pil_img, max_side=1800, quality=92):
    img = pil_img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        r = max_side / float(max(w, h))
        img = img.resize((max(1,int(w*r)), max(1,int(h*r))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

def build_rank_image_variants(pil_img):
    img = pil_img.convert("RGB")
    w, h = img.size
    out = [("元画像", pil_to_jpeg_bytes(img, 1800, 92))]
    if w >= h * 1.25:
        mid, ov = w // 2, int(w * .04)
        out.append(("左の表", pil_to_jpeg_bytes(img.crop((0, 0, min(w, mid+ov), h)), 1600, 92)))
        out.append(("右の表", pil_to_jpeg_bytes(img.crop((max(0, mid-ov), 0, w, h)), 1600, 92)))
    return out

def crop_iv_gauge_bytes(pil_img):
    img = pil_img.convert("RGB")
    w, h = img.size
    crop = ImageEnhance.Sharpness(ImageEnhance.Contrast(img.crop((int(w*.04), int(h*.58), int(w*.62), int(h*.90))).filter(ImageFilter.SHARPEN)).enhance(1.15)).enhance(1.2)
    return pil_to_jpeg_bytes(crop, 1200, 90)

def _parse_json_dict(raw):
    c = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.S).strip()
    try:
        p = json.loads(c)
        return p if isinstance(p, dict) else None
    except Exception:
        return None

@st.cache_data(ttl=3600)
def ask_gemini_read_my_screenshots(api_key, payloads):
    client = genai.Client(api_key=api_key)
    contents = ['ポケモンGOの個体値(攻/防/HP 0-15)をJSON {"shots":[{"name":"","pokemon":"","atk":0,"def":0,"hp":0}]} で返して。']
    for item in payloads:
        o = json.loads(item)
        contents += [f"[スクショ:{o['name']}]", genai.types.Part.from_bytes(data=bytes.fromhex(o["crop_hex"]), mime_type="image/jpeg")]
    p = _parse_json_dict(client.models.generate_content(model="gemini-3.5-flash-lite", contents=contents).text)
    return p.get("shots", []) if p and isinstance(p.get("shots"), list) else []

@st.cache_data(ttl=3600)
def ask_gemini_check_in_image(api_key, variants, targets):
    client = genai.Client(api_key=api_key)
    lines = [f"- {json.loads(x)['label']}: {json.loads(x)['iv']}" for x in targets]
    prompt = "個体値表から指定の攻/防/HPを探し、JSON {\"pokemon\":\"\",\"cp_cap\":1500,\"results\":[{\"source\":\"\",\"iv\":\"\",\"found\":\"あり/なし\",\"rank\":\"\",\"location\":\"\",\"detail\":\"\"}],\"summary\":\"\"} で返して。\n" + "\n".join(lines)
    contents = [prompt]
    for label, rb in variants:
        contents += [f"[順位表:{label}]", genai.types.Part.from_bytes(data=rb, mime_type="image/jpeg")]
    raw = client.models.generate_content(model="gemini-3.5-flash-lite", contents=contents).text
    p = _parse_json_dict(raw)
    if p and isinstance(p.get("results"), list):
        for r in p["results"]:
            fv, rv = str(r.get("found","")).strip(), str(r.get("rank","")).strip()
            if fv == "あり" and (not rv or "該当なし" in rv): r["rank"] = "表内で確認"
            if fv == "なし" and "位" in rv and "該当なし" not in rv: r["found"] = "あり"
        return p
    return {"pokemon":"","cp_cap":None,"results":[{"source":"画像AI","iv":"-","found":"-","rank":"出力確認","location":"-","detail":raw or ""}],"summary":""}

def render_circle_iv_selector(atk_v, def_v, hp_v, gen_num):
    aj = "null" if atk_v is None else str(atk_v)
    dj = "null" if def_v is None else str(def_v)
    hj = "null" if hp_v is None else str(hp_v)
    html = f"""
    <div id="ivp-{gen_num}" style="font-family:-apple-system,sans-serif;padding-bottom:6px;">
      <div style="font-size:13px;font-weight:700;margin-bottom:8px;">選択中：<span id="ivs">{atk_v if atk_v is not None else "?"} / {def_v if def_v is not None else "?"} / {hp_v if hp_v is not None else "?"}</span></div>
      <div id="rows"></div>
    </div>
    <script>(function(){{
      const st={{atk:{aj},def:{dj},hp:{hj}}};
      const defs=[["atk","こうげき"],["def","ぼうぎょ"],["hp","HP"]];
      const box=document.getElementById("rows"), sum=document.getElementById("ivs");
      function sync(){{try{{const u=new URL(window.parent.location.href);["atk","def","hp"].forEach(k=>st[k]!==null?u.searchParams.set(k,st[k]):u.searchParams.delete(k));window.parent.history.replaceState({{}},"",u);}}catch(e){{}}}}
      function draw(){{
        sum.textContent=(st.atk??"?")+" / "+(st.def??"?")+" / "+(st.hp??"?");
        box.innerHTML="";
        defs.forEach(([k,lbl])=>{{
          const w=document.createElement("div"); w.style.marginBottom="10px";
          const t=document.createElement("div"); t.textContent=lbl; t.style.cssText="font-size:12px;font-weight:600;margin-bottom:5px;";
          const s=document.createElement("div"); s.style.cssText="display:flex;gap:3px;align-items:center;";
          for(let n=0;n<=15;n++){{
            const sel=st[k]===n, b=document.createElement("button");
            b.type="button"; b.textContent=n;
            b.style.cssText=`flex:1 1 0;min-width:0;height:22px;border-radius:999px;border:${{sel?"1.5px solid #c94a4a":"1px solid rgba(150,150,150,.4)"}};background:${{sel?"#e56b6f":"rgba(229,107,111,.28)"}};color:${{sel?"#fff":"inherit"}};font-size:11px;font-weight:${{sel?800:600}};padding:0;cursor:pointer;`;
            b.onclick=()=>{{st[k]=st[k]===n?null:n;sync();draw();}};
            s.appendChild(b);
          }}
          w.append(t,s); box.appendChild(w);
        }});
      }}
      draw();
    }})();</script>"""
    components.html(html, height=220, scrolling=False)

st.subheader("個体値一括チェッカー")
view_mode = st.radio("表示モード", ["個体値チェッカー", "履歴"], key="view_mode", horizontal=True, label_visibility="collapsed")

if view_mode == "履歴":
    st.markdown("#### 📌 保存した個体値")
    if not st.session_state.saved_ivs:
        st.caption("保存した個体値はありません。")
    else:
        if st.button("🗑️ 保存個体値を全削除", key="h_del_all", use_container_width=True):
            st.session_state.saved_ivs = []; st.rerun()
        for i, siv in enumerate(list(st.session_state.saved_ivs)):
            a, b = st.columns([5, 1])
            a.write(f"・ **{siv[0]}/{siv[1]}/{siv[2]}**")
            if b.button("削除", key=f"h_del_{i}", use_container_width=True):
                st.session_state.saved_ivs.pop(i); st.rerun()
    if st.session_state.best_iv_record:
        st.markdown("#### 🏆 最高順位記録")
        render_best_iv_card("hist", show_save_button=False)
    st.markdown("---")
    st.markdown("#### 🕒 URL履歴")
    if not st.session_state.url_history:
        st.caption("URL履歴はありません。")
    else:
        if st.button("🗑️ URL履歴を一括削除", key="h_url_all", use_container_width=True):
            st.session_state.url_history = []; st.rerun()
        for i, item in enumerate(st.session_state.url_history):
            a, b = st.columns([5, 1])
            if a.button(item["label"], key=f"h_use_{i}", use_container_width=True):
                apply_history_url(item["url"]); st.session_state.view_mode = "個体値チェッカー"; st.rerun()
            a.caption(item["url"])
            if b.button("消す", key=f"h_rm_{i}", use_container_width=True):
                st.session_state.url_history.pop(i); st.rerun()
else:
    c1, c2 = st.columns([6, 1])
    url = c1.text_input("URL", key="url_input", on_change=on_url_change, placeholder="URLを貼り付け", label_visibility="collapsed")
    c2.button("✕", on_click=clear_url, use_container_width=True)

    ref_files = st.file_uploader("順位表・厳選ラインの画像（1枚〜複数OK）", type=["png","jpg","jpeg","webp"], accept_multiple_files=True, key=f"ref_files_{st.session_state.ref_gen}")
    if ref_files:
        st.button("🖼️ 貼った画像を消す", on_click=clear_ref_shots, use_container_width=True)

    if st.session_state.url_history:
        hmap = {x["url"]: x["label"] for x in st.session_state.url_history}
        st.selectbox("履歴", [""] + list(hmap), key="history_picker", on_change=on_history_pick, format_func=lambda u: "履歴からポケモンを選ぶ..." if u == "" else hmap.get(u, u), label_visibility="collapsed")

    gen = st.session_state.input_gen
    files = st.file_uploader("自分の個体値スクショ（複数OK）", type=["png","jpg","jpeg","webp"], accept_multiple_files=True, key=f"files_{gen}")
    render_circle_iv_selector(st.session_state.iv_atk, st.session_state.iv_def, st.session_state.iv_hp, gen)

    qp_now = st.query_params
    def _qp(k, sk):
        return int(qp_now[k]) if (k in qp_now and qp_now[k].isdigit() and 0 <= int(qp_now[k]) <= 15) else st.session_state[sk]
    cur_atk, cur_def, cur_hp = _qp("atk","iv_atk"), _qp("def","iv_def"), _qp("hp","iv_hp")
    has_sel = None not in (cur_atk, cur_def, cur_hp)

    s1, s2 = st.columns(2)
    if s1.button("💾 この個体値を保存", use_container_width=True, disabled=not has_sel):
        save_iv_tuple((cur_atk, cur_def, cur_hp)); reset_current_selection(); st.rerun()
    if s2.button("🧹 選択クリア", use_container_width=True):
        reset_current_selection(); st.rerun()

    if st.session_state.saved_ivs:
        st.caption("📌 保存した個体値：" + " / ".join(f"{a}/{d}/{h}" for a,d,h in st.session_state.saved_ivs))

    render_best_iv_card("main", show_save_button=True)

    if files or cur_atk is not None or cur_def is not None or cur_hp is not None or st.session_state.saved_ivs or st.session_state.best_iv_record or ref_files:
        st.button("🗑️ 入力・保存をすべてリセット", on_click=reset_all_inputs, use_container_width=True)

    if st.button("一括判定する", type="primary", use_container_width=True):
        st.session_state.iv_atk, st.session_state.iv_def, st.session_state.iv_hp = cur_atk, cur_def, cur_hp
        sync_qp_from_state()
        use_url, use_ref = url.strip().startswith("http"), bool(ref_files)
        api_key = get_gemini_api_key()
        cands = [{"src":"保存した個体値","iv":s} for s in st.session_state.saved_ivs]
        if has_sel and not any(x["iv"] == (cur_atk,cur_def,cur_hp) for x in cands):
            cands.append({"src":"丸数字選択","iv":(cur_atk,cur_def,cur_hp)})

        if not use_url and not use_ref:
            st.error("URLを入れるか、順位表の画像を貼り付けてください。")
        elif not files and not cands:
            st.error("スクショを入れるか、丸数字で個体値を選んでください。")
        else:
            shot_items = []
            if files:
                pil_shots, payloads = [], []
                for f in files:
                    img = Image.open(f).convert("RGB")
                    pil_shots.append((f.name, img))
                    payloads.append(json.dumps({"name":f.name,"crop_hex":crop_iv_gauge_bytes(img).hex()}))
                ai_shots = []
                if api_key:
                    with st.spinner("スクショを読み取り中..."):
                        try: ai_shots = ask_gemini_read_my_screenshots(api_key, tuple(payloads))
                        except Exception: ai_shots = []
                for i, (fname, img) in enumerate(pil_shots):
                    iv_tup, poke = None, ""
                    if i < len(ai_shots):
                        s = ai_shots[i]; poke = (s.get("pokemon") or "").strip()
                        try:
                            t = (int(s["atk"]), int(s["def"]), int(s["hp"]))
                            if all(0 <= x <= 15 for x in t): iv_tup = t
                        except Exception: pass
                    if iv_tup is None: iv_tup = extract_iv_fallback(img)
                    shot_items.append({"src": f"{fname}（{poke}）" if poke else fname, "iv": iv_tup})

            items = shot_items + cands
            targets = tuple(json.dumps({"label":it["src"],"iv":f"{it['iv'][0]}/{it['iv'][1]}/{it['iv'][2]}" if it["iv"] else "読み取り失敗"}, ensure_ascii=False) for it in items)

            if use_url:
                st.markdown("---"); st.header("🌐 URL判定の結果")
                try:
                    soup = BeautifulSoup(requests.get(url.strip(), headers={"User-Agent":"Mozilla/5.0"}, timeout=10).content, "html.parser")
                    raw_n, p_name, cond, cap, max_pl = extract_info(soup, url.strip())
                    add_url_history(url.strip(), p_name); st.session_state.last_url = url.strip()
                    post_st, pre_n, pre_st = find_stats(raw_n)
                    rmap = parse_rank_table(soup)
                    st.subheader(f"🔍 {p_name}")
                    if cond: st.caption(f"条件：{cond}")
                    rows = []
                    for it in items:
                        iv = it["iv"]
                        if not iv: rows.append({"元":it["src"],"個体値":"-","順位":"-","進化前上限":"-","進化後CP":"-"}); continue
                        ivs = f"{iv[0]}/{iv[1]}/{iv[2]}"
                        if iv in rmap:
                            inf = rmap[iv]; pl = parse_pl(inf["pl"]); rdisp = f"{inf['r']}位"
                            consider_best_iv(ivs, rdisp, it["src"], f"URL表（{p_name}）")
                            rows.append({"元":it["src"],"個体値":ivs,"順位":rdisp,"進化前上限":calc_pre_evo_limit_text(post_st,pre_n,pre_st,iv,cap,pl or max_pl),"進化後CP":f"CP{inf['cp']} (PL{inf['pl']})"})
                        elif "9db.jp" in url.strip() and (r9 := query_9db_single_iv(url.strip(), *iv)):
                            consider_best_iv(ivs, r9["rank_disp"], it["src"], f"9db（{p_name}）")
                            rows.append({"元":it["src"],"個体値":ivs,"順位":r9["rank_disp"],"進化前上限":calc_pre_evo_limit_text(post_st,pre_n,pre_st,iv,cap,r9["pl"] or max_pl),"進化後CP":f"{r9['cp']} (PL{r9['pl']:g})" if r9["pl"] is not None else r9["cp"]})
                        else:
                            rows.append({"元":it["src"],"個体値":ivs,"順位":"圏外","進化前上限":"-","進化後CP":"-"})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(f"URL解析エラー: {e}")

            if use_ref:
                st.markdown("---"); st.header("🖼️ 自分で貼った画像判定の結果")
                if not api_key: st.error("GEMINI_API_KEY が未設定です。")
                else:
                    try:
                        variants = []
                        for rf in ref_files: variants.extend(build_rank_image_variants(Image.open(rf)))
                        res = ask_gemini_check_in_image(api_key, tuple(variants), targets)
                        det_poke = (res.get("pokemon") or "").strip()
                        try: det_cap = int(res["cp_cap"]) if res.get("cp_cap") is not None else None
                        except Exception: det_cap = None
                        post_st, pre_n, pre_st = find_stats(det_poke) if det_poke else (None,"",None)
                        img_rows = []
                        for r in res.get("results", []):
                            fv, rv, iv_s, loc, src = str(r.get("found","")).strip(), r.get("rank","-"), r.get("iv","-"), r.get("location","-"), r.get("source","-")
                            if fv == "あり": consider_best_iv(iv_s, rv, src, f"画像:{loc}")
                            lim = "-"
                            if (m := re.fullmatch(r"\s*(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})\s*", str(iv_s or ""))) and pre_st:
                                t = (int(m.group(1)),int(m.group(2)),int(m.group(3)))
                                if all(0 <= x <= 15 for x in t): lim = calc_pre_evo_limit_text(post_st,pre_n,pre_st,t,det_cap)
                            img_rows.append({"指定元":src,"個体値":iv_s,"完全一致":fv or "-","順位":rv,"進化前上限":lim,"場所":loc,"メモ":r.get("detail","-")})
                        if img_rows: st.dataframe(pd.DataFrame(img_rows), use_container_width=True, hide_index=True)
                        if res.get("summary"): st.caption(f"画像まとめ：{res['summary']}")
                    except Exception as e:
                        st.error(f"画像照合エラー: {e}")
