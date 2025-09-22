import streamlit as st
import re
import joblib


MODEL_PATH = "fake_news_model_NLP.pkl"

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model

model = load_model()
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(s: str) -> str:
    s = re.sub(r'http\S+', ' ', str(s))
    s = re.sub(r'[^a-zA-Z]', ' ', s)
    s = s.lower()
    s = re.sub(r'\s+', ' ', s).strip()
    return s




# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="NLP mini project",layout='centered')
st.markdown("News Authenticator")

full_text = st.text_area("Enter news here: ",height=200)

if st.button("Verify News"):
    if full_text:
        cleaned = clean_text(full_text)
        X_input = vectorizer.transform([cleaned])
        pred = model.predict(X_input)[0]          # ✔
        try:
            proba = model.predict_proba(X_input)[0]
            prob_real = proba[1] if len(proba) > 1 else None
        except Exception:
            prob_real = None
        
        if str(pred) == '0':
            st.error("This news seems **FAKE**")
        else:
            st.success("This news seems **REAL**")
        if prob_real is not None:
            st.write(f"Confidence (REAL): **{prob_real:.2%}**")
    else:
        st.error("Please paste some news to verify")