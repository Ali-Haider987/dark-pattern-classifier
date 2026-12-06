"""Streamlit app - Dark Pattern Text Classifier.  Run locally: streamlit run app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE = Path(__file__).parent
CONFIDENCE_WARNING = 0.60

DESCRIPTIONS = {
    "Scarcity": ("📦", "Signals that a product is limited or running out, to make you buy quickly."),
    "Urgency": ("⏰", "Uses deadlines, countdowns or limited-time offers to rush your decision."),
    "Social Proof": ("👥", "Shows what other shoppers are doing or buying to influence you."),
    "Misdirection": ("🎭", "Steers your choice with guilt-tripping wording or tricky design (e.g. confirmshaming)."),
    "Obstruction": ("🚧", "Makes an action, such as cancelling a subscription, harder than it should be."),
    "Not Dark Pattern": ("✅", "Ordinary website text (menus, product names, descriptions) with no manipulative pattern."),
}
EXAMPLES = {
    "Scarcity": "Hurry! Only 2 left in stock",
    "Urgency": "Sale ends in 02:15:33 - limited time offer",
    "Social Proof": "Sarah from Texas just purchased this 5 minutes ago",
    "Misdirection": "No thanks, I don't want to save money",
    "Obstruction": "To cancel your membership you must call our customer service line",
    "Not Dark Pattern": "Men's Running Shoes - Free returns and customer reviews",
}


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(BASE / "models" / "vectorizer.joblib")
    model = joblib.load(BASE / "models" / "model.joblib")
    meta = json.loads((BASE / "models" / "metadata.json").read_text())
    return vectorizer, model, meta


st.set_page_config(page_title="Dark Pattern Detector", page_icon="🕵️", layout="centered")
vectorizer, model, meta = load_artifacts()

# ---------------------------------------------------------------- header
st.title("🕵️ Dark Pattern Detector")
st.write(
    "Paste text from an online shop (a banner, pop-up, button or message) and the model will "
    "tell you which **type of dark pattern** it uses, or whether it is just normal text."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "Multiclass text classifier trained on the *Dark Patterns at Scale* dataset "
        "(Mathur et al., Princeton, 2019) plus normal shop text from Yada et al. (2022)."
    )
    best = meta["best_model"]
    m = meta["metrics"][best]
    st.metric("Model", best)
    c1, c2 = st.columns(2)
    c1.metric("Test accuracy", f"{m['Test Accuracy']:.1%}")
    c2.metric("Macro F1", f"{m['F1 (macro)']:.1%}")
    st.caption("Features: TF-IDF on word 1-2 grams.")
    st.divider()
    st.subheader("Categories")
    for cls in meta["classes"]:
        icon, desc = DESCRIPTIONS.get(cls, ("", ""))
        st.markdown(f"**{icon} {cls}**  \n{desc}")

# ---------------------------------------------------------------- input
if "text" not in st.session_state:
    st.session_state.text = ""

st.subheader("Try an example")
cols = st.columns(3) + st.columns(3)  # two rows of three buttons
for col, (label, example) in zip(cols, EXAMPLES.items()):
    if col.button(label, use_container_width=True):
        st.session_state.text = example

text = st.text_area("Enter website text", key="text", height=120,
                    placeholder="e.g. Only 3 items left - order soon!")

if st.button("Classify", type="primary"):
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Please enter some text first.")
    else:
        X = vectorizer.transform([cleaned])
        proba = model.predict_proba(X)[0]
        probs = pd.Series(proba, index=model.classes_).sort_values(ascending=False)
        top, conf = probs.index[0], probs.iloc[0]
        icon, desc = DESCRIPTIONS.get(top, ("", ""))

        if top == "Not Dark Pattern":
            st.success(f"### {icon} Predicted category: **{top}**")
        else:
            st.error(f"### {icon} Dark pattern detected: **{top}**")
        st.write(desc)
        st.metric("Confidence", f"{conf:.1%}")

        if conf < CONFIDENCE_WARNING:
            st.warning("Low confidence - the model is unsure. The text may be unlike its training data "
                       "or mix several types, so treat this prediction with caution.")

        st.subheader("Probability for each category")
        st.bar_chart(probs.rename("probability"), horizontal=True)
        with st.expander("Show exact scores and cleaned text"):
            st.dataframe(probs.map("{:.2%}".format).rename("probability"))
            st.code(cleaned)

st.caption("Educational project - predictions can be wrong, especially for text unlike the training data.")
