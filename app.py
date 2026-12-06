"""Dark Pattern Detector - Streamlit app.   Run locally: streamlit run app.py"""
import html
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE = Path(__file__).parent
CONFIDENCE_WARNING = 0.60
MAX_CHARS = 500

# icon, accent colour, one-line summary (guide), longer explanation (result card)
CATEGORIES = {
    "Scarcity": ("📦", "#F59E0B",
                 "Signals that stock is limited or about to run out.",
                 "This message suggests supply is limited, nudging you to buy before the item is gone."),
    "Urgency": ("⏰", "#EF4444",
                "Uses deadlines or countdowns to rush your decision.",
                "This message creates time pressure with a deadline or countdown, so you decide before thinking it through."),
    "Social Proof": ("👥", "#3B82F6",
                     "Shows what other shoppers are doing or buying.",
                     "This message attempts to influence decision-making by showing what other users are doing."),
    "Misdirection": ("🎭", "#EC4899",
                     "Steers your choice with guilt-tripping wording or tricky design.",
                     "This message steers your choice using emotional or guilt-tripping wording, so the option that benefits the shop feels like the right one."),
    "Obstruction": ("🚧", "#14B8A6",
                    "Makes an action, like cancelling, harder than it should be.",
                    "This message makes an action such as cancelling or opting out harder than signing up was."),
    "Not Dark Pattern": ("✅", "#22C55E",
                         "Ordinary website text with no manipulative pattern.",
                         "This looks like ordinary website text (a menu label, product name or description) with no manipulative pattern."),
}
# darker shade of each accent, used for small text on the light background
TEXT_COLORS = {"Scarcity": "#B45309", "Urgency": "#DC2626", "Social Proof": "#2563EB",
               "Misdirection": "#DB2777", "Obstruction": "#0F766E", "Not Dark Pattern": "#15803D"}
GUIDE_ORDER = ["Scarcity", "Urgency", "Social Proof", "Misdirection", "Obstruction", "Not Dark Pattern"]
EXAMPLES = [
    "Only 2 items left in stock!",
    "1200 people purchased today",
    "Offer ends in 15 minutes",
    "No thanks, continue without discount",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root{--bg:#FAFAFA;--surface:#FFFFFF;--border:rgba(24,24,27,.09);--border-strong:rgba(24,24,27,.22);
  --text:#18181B;--muted:#52525B;--faint:#71717A;--placeholder:#A1A1AA;--track:rgba(24,24,27,.08);--accent:#7C3AED;}

html, body, .stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif !important;color:var(--text);}
.stApp{background:radial-gradient(900px 420px at 50% -140px, rgba(124,58,237,.11), transparent 70%), var(--bg) !important;}
.stApp p, .stApp div, .stApp textarea, .stApp button, .stApp summary{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;}

/* hide Streamlit chrome + sidebar */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu,
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"]{display:none !important;}
.block-container{max-width:1100px !important;padding:4.5rem 1.5rem 3rem !important;}

/* ---------- hero ---------- */
.hero{text-align:center;margin:0 0 40px;}
.hero-title{font-size:48px;font-weight:700;letter-spacing:-0.035em;line-height:1.1;margin:0 0 14px;color:var(--text);}
.stApp .hero .hero-sub{font-size:16px;line-height:1.6;color:var(--muted);max-width:560px;margin:0 auto 24px !important;text-align:center;}
.pills{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;}
.pill{display:inline-flex;align-items:center;gap:8px;padding:7px 15px;border-radius:999px;background:var(--surface);
  border:1px solid var(--border);font-size:13px;color:var(--muted);box-shadow:0 1px 2px rgba(24,24,27,.04);}
.pill b{color:var(--text);font-weight:600;}

/* ---------- cards ---------- */
.card, .st-key-input_card{background:rgba(255,255,255,.85);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid var(--border);border-radius:20px;padding:30px;
  box-shadow:0 1px 2px rgba(24,24,27,.04), 0 16px 36px -16px rgba(24,24,27,.14);}
.st-key-input_card{gap:1.1rem;}
.section-title{font-size:28px;font-weight:600;letter-spacing:-0.02em;margin:0 0 6px;color:var(--text);}
.section-sub{font-size:15px;color:var(--muted);margin:0;line-height:1.55;}
.label-sm{font-size:12px;font-weight:500;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin:10px 0 0 !important;}
.hint{font-size:13px;color:var(--faint);line-height:1.5;margin:0 0 6px;}

/* ---------- textarea ---------- */
.stTextArea div:has(> textarea), .stTextArea [data-baseweb="base-input"], .stTextArea div:has(> textarea) > div{background:var(--surface) !important;}
.stTextArea div:has(> textarea){border:1px solid var(--border) !important;border-radius:16px !important;
  box-shadow:0 1px 2px rgba(24,24,27,.04);transition:border-color .2s ease, box-shadow .2s ease;}
.stTextArea div:has(> textarea):hover{border-color:var(--border-strong) !important;}
.stTextArea div:has(> textarea):focus-within{border-color:#7C3AED !important;box-shadow:0 0 0 4px rgba(124,58,237,.14) !important;}
.stTextArea textarea{background:var(--surface) !important;color:var(--text) !important;-webkit-text-fill-color:var(--text) !important;
  caret-color:#7C3AED;border-radius:16px !important;font-size:16px !important;line-height:1.6 !important;
  padding:18px 20px !important;min-height:130px;font-family:'Inter',system-ui,sans-serif !important;}
.stTextArea textarea::placeholder{color:var(--placeholder) !important;-webkit-text-fill-color:var(--placeholder) !important;opacity:1;}
[data-testid="InputInstructions"]{color:var(--faint) !important;font-size:12px !important;}

/* ---------- example chips (wrap naturally) ---------- */
.st-key-chips{flex-direction:row !important;flex-wrap:wrap !important;gap:10px !important;}
.st-key-chips > div, .st-key-chips [data-testid="stElementContainer"]{width:auto !important;flex:0 0 auto;}
.st-key-chips button, .st-key-chips button p{white-space:nowrap !important;overflow:visible !important;text-overflow:clip !important;}

/* ---------- buttons ---------- */
.stButton button p{color:inherit !important;font-size:inherit !important;font-weight:inherit !important;}
.stButton button[data-testid="stBaseButton-secondary"], .stButton button[kind="secondary"]{
  background:var(--surface) !important;border:1px solid var(--border) !important;color:#3F3F46 !important;
  border-radius:999px !important;padding:6px 14px !important;min-height:0 !important;font-size:13.5px !important;font-weight:500 !important;
  line-height:1.4 !important;box-shadow:0 1px 2px rgba(24,24,27,.04);transition:all .18s ease;}
.stButton button[data-testid="stBaseButton-secondary"]:hover, .stButton button[kind="secondary"]:hover{
  background:rgba(124,58,237,.07) !important;border-color:rgba(124,58,237,.45) !important;color:#5B21B6 !important;transform:translateY(-1px);}
.stButton button[data-testid="stBaseButton-primary"], .stButton button[kind="primary"]{
  background:linear-gradient(135deg,#7C3AED,#4F46E5) !important;border:none !important;color:#fff !important;border-radius:12px !important;
  padding:12px 22px !important;font-size:15px !important;font-weight:600 !important;letter-spacing:-0.005em;
  box-shadow:0 8px 20px -8px rgba(124,58,237,.55);transition:transform .18s ease, box-shadow .18s ease, filter .18s ease;}
.stButton button[data-testid="stBaseButton-primary"]:hover, .stButton button[kind="primary"]:hover{
  transform:translateY(-2px);box-shadow:0 16px 30px -10px rgba(124,58,237,.65);filter:brightness(1.06);color:#fff !important;}
.stButton button:focus:not(:active){box-shadow:0 0 0 4px rgba(124,58,237,.2) !important;}

/* ---------- result card ---------- */
.result{position:relative;overflow:hidden;margin-top:24px;animation:fadeUp .5s ease both;border-color:var(--accent-line);}
.result::before{content:"";position:absolute;inset:0;pointer-events:none;
  background:radial-gradient(560px 220px at 0% 0%, var(--accent-soft), transparent 70%);}
.result > *{position:relative;}
.result-top{display:flex;gap:32px;align-items:center;}
.ring{width:136px;height:136px;border-radius:50%;flex:none;display:grid;place-items:center;
  background:conic-gradient(var(--accent) var(--p), var(--track) 0);}
.ring-inner{width:108px;height:108px;border-radius:50%;background:var(--surface);display:flex;flex-direction:column;align-items:center;justify-content:center;
  box-shadow:0 1px 3px rgba(24,24,27,.08);}
.ring-num{font-size:23px;font-weight:700;letter-spacing:-0.02em;color:var(--text);line-height:1.1;}
.ring-label{font-size:10.5px;color:var(--faint);text-transform:uppercase;letter-spacing:.1em;margin-top:3px;}
.eyebrow{font-size:12px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--accent-text);margin:0 0 10px;}
.result-title{display:flex;align-items:center;gap:12px;font-size:30px;font-weight:700;letter-spacing:-0.025em;color:var(--text);margin:0 0 10px;}
.icon-badge{display:inline-grid;place-items:center;width:40px;height:40px;border-radius:12px;font-size:20px;
  background:var(--accent-soft);border:1px solid var(--accent-line);flex:none;}
.icon-badge.sm{width:34px;height:34px;font-size:16px;border-radius:10px;}
.desc{font-size:15px;line-height:1.65;color:var(--muted);margin:0;max-width:600px;}
.quote{font-size:13px;color:var(--faint);margin:14px 0 0;padding-top:14px;border-top:1px solid var(--border);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.note{font-size:13.5px;color:#92400E;background:#FFFBEB;border:1px solid #FDE68A;
  border-radius:10px;padding:10px 14px;margin:14px 0 0;line-height:1.5;max-width:600px;}
.bars{margin-top:26px;padding-top:20px;border-top:1px solid var(--border);}
.bars-title{font-size:12px;font-weight:500;letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin:0 0 8px;}
.bar-row{display:grid;grid-template-columns:150px 1fr 56px;align-items:center;gap:14px;font-size:14px;color:var(--muted);padding:7px 0;}
.bar{height:6px;border-radius:99px;background:var(--track);overflow:hidden;}
.bar > span{display:block;height:100%;border-radius:99px;animation:grow .8s cubic-bezier(.2,.8,.2,1) both;}
.bar-val{text-align:right;font-variant-numeric:tabular-nums;color:#3F3F46;font-size:13px;}

/* ---------- guide accordion ---------- */
.guide{margin-top:24px;padding:26px 30px 14px;}
.guide .section-title{margin-bottom:4px;}
.guide details{border-top:1px solid var(--border);}
.guide details:first-of-type{margin-top:18px;}
.guide summary{list-style:none;cursor:pointer;display:flex;align-items:center;gap:14px;padding:15px 2px;font-size:16px;font-weight:500;color:var(--text);transition:color .15s;}
.guide summary:hover{color:#6D28D9;}
.guide summary::-webkit-details-marker{display:none;}
.guide .chev{margin-left:auto;color:var(--faint);transition:transform .2s ease;font-size:18px;}
.guide details[open] .chev{transform:rotate(90deg);}
.guide details p{margin:0 0 16px 48px;color:var(--muted);font-size:15px;line-height:1.6;}

.footer{text-align:center;font-size:12.5px;color:var(--placeholder);margin-top:36px;line-height:1.6;}

@keyframes fadeUp{from{opacity:0;transform:translateY(12px);}to{opacity:1;transform:none;}}
@keyframes grow{from{width:0 !important;}}

@media (max-width:640px){
  .block-container{padding:2.5rem 1rem 2rem !important;}
  .hero-title{font-size:34px;}
  .card, .st-key-input_card{padding:20px;}
  .result-top{flex-direction:column;align-items:flex-start;gap:20px;}
  .bar-row{grid-template-columns:112px 1fr 48px;gap:10px;}
  .guide details p{margin-left:0;}
}
</style>
"""


# ------------------------------------------------------------------ helpers
def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def flat(markup):
    """Collapse HTML to one line so Streamlit's markdown parser never treats it as code."""
    return " ".join(line.strip() for line in markup.strip().splitlines())


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(BASE / "models" / "vectorizer.joblib")
    model = joblib.load(BASE / "models" / "model.joblib")
    meta = json.loads((BASE / "models" / "metadata.json").read_text())
    return vectorizer, model, meta


def use_example(example):
    st.session_state.text = example


def result_card(res):
    probs = res["probs"]
    top, conf = probs.index[0], float(probs.iloc[0])
    icon, color, _, long_desc = CATEGORIES.get(top, ("•", "#8B5CF6", "", ""))
    is_normal = top == "Not Dark Pattern"
    style = (f"--accent:{color};--accent-text:{TEXT_COLORS.get(top, color)};"
             f"--accent-soft:{rgba(color, .12)};--accent-line:{rgba(color, .30)};")

    warn = ""
    if conf < CONFIDENCE_WARNING:
        warn = ('<div class="note">Low confidence. The model is unsure, so the text may be unlike its training '
                "data or mix several types. Treat this prediction with caution.</div>")

    bars = ""
    for name, p in probs.iloc[1:].items():
        c = CATEGORIES.get(name, ("", "#71717A", "", ""))[1]
        bars += (f'<div class="bar-row"><span>{html.escape(name)}</span>'
                 f'<div class="bar"><span style="width:{p * 100:.1f}%;background:{c}"></span></div>'
                 f'<span class="bar-val">{p:.1%}</span></div>')

    shown = res["text"] if len(res["text"]) <= 140 else res["text"][:137] + "..."
    return flat(f"""
    <div class="card result" style="{style}">
      <div class="result-top">
        <div class="ring" style="--p:{conf * 100:.1f}%">
          <div class="ring-inner"><span class="ring-num">{conf:.1%}</span><span class="ring-label">confidence</span></div>
        </div>
        <div>
          <div class="eyebrow">{"No dark pattern found" if is_normal else "Dark pattern detected"}</div>
          <div class="result-title"><span class="icon-badge">{icon}</span>{html.escape(top)}</div>
          <p class="desc">{long_desc}</p>
          {warn}
        </div>
      </div>
      <div class="quote">&ldquo;{html.escape(shown)}&rdquo;</div>
      <div class="bars"><div class="bars-title">Other categories</div>{bars}</div>
    </div>""")


def guide_card():
    rows = ""
    for name in GUIDE_ORDER:
        icon, color, short, _ = CATEGORIES[name]
        s = f"--accent-soft:{rgba(color, .12)};--accent-line:{rgba(color, .30)};"
        rows += (f'<details><summary><span class="icon-badge sm" style="{s}">{icon}</span>{name}'
                 f'<span class="chev">&rsaquo;</span></summary><p>{short}</p></details>')
    return flat(f"""
    <div class="card guide">
      <div class="section-title">Category guide</div>
      <p class="section-sub">What each label means.</p>
      {rows}
    </div>""")


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Dark Pattern Detector", page_icon="🛡️", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
vectorizer, model, meta = load_artifacts()

best = meta["metrics"][meta["best_model"]]
st.markdown(flat(f"""
<div class="hero">
  <div class="hero-title">🛡️ Dark Pattern Detector</div>
  <p class="hero-sub">Analyze website messages and identify deceptive UX patterns using machine learning.</p>
  <div class="pills">
    <span class="pill"><b>{best['Test Accuracy']:.1%}</b> Accuracy</span>
    <span class="pill"><b>{best['F1 (macro)']:.1%}</b> Macro F1</span>
    <span class="pill"><b>{len(meta['classes'])}</b> Categories</span>
  </div>
</div>"""), unsafe_allow_html=True)

if "text" not in st.session_state:
    st.session_state.text = ""
if "result" not in st.session_state:
    st.session_state.result = None

with st.container(key="input_card"):
    st.markdown(flat("""
        <div class="section-title">Analyze a message</div>
        <p class="section-sub">Paste text from a shop's banner, pop-up or button, or start with an example.</p>"""),
                unsafe_allow_html=True)
    st.markdown('<p class="label-sm">Try an example</p>', unsafe_allow_html=True)
    with st.container(key="chips"):
        for i, ex in enumerate(EXAMPLES):
            st.button(ex, key=f"ex{i}", type="secondary", on_click=use_example, args=(ex,))

    text = st.text_area("Website text", key="text", height=150, max_chars=MAX_CHARS, label_visibility="collapsed",
                        placeholder='Paste website text here... e.g. "Only 2 rooms left at this price"')
    foot_l, foot_r = st.columns([2.6, 1])
    foot_l.markdown('<p class="hint">Built for text that appears on shopping sites (banners, buttons, notifications). '
                    "It is not designed for reviews or articles about dark patterns.</p>", unsafe_allow_html=True)
    analyze = foot_r.button("Analyze Pattern", type="primary", use_container_width=True)

if analyze:
    cleaned = clean_text(text)
    if not cleaned:
        st.session_state.result = None
        st.markdown('<div class="note" style="margin-top:20px">Please enter some text to analyze.</div>',
                    unsafe_allow_html=True)
    else:
        proba = model.predict_proba(vectorizer.transform([cleaned]))[0]
        probs = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
        st.session_state.result = {"text": text.strip(), "probs": probs}

if st.session_state.result:
    st.markdown(result_card(st.session_state.result), unsafe_allow_html=True)

st.markdown(guide_card(), unsafe_allow_html=True)
st.markdown(flat(f"""
<div class="footer">Educational project &middot; {html.escape(meta['best_model'])} + TF-IDF<br>
Data: Mathur et al. (2019) and Yada et al. (2022). Predictions can be wrong.</div>"""), unsafe_allow_html=True)
