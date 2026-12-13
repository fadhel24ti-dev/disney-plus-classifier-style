import re
import joblib
import streamlit as st

st.set_page_config(
    page_title="Disney+ Content Classifier",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Custom streaming-inspired theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #071426;
    --navy2: #0b1d35;
    --blue: #123c70;
    --cyan: #39b9ff;
    --purple: #9b6cff;
    --text: #f5f7fb;
    --muted: #aebbd0;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 85% 8%, rgba(69, 111, 255, .20), transparent 28%),
      radial-gradient(circle at 10% 35%, rgba(139, 92, 246, .13), transparent 30%),
      linear-gradient(135deg, #050d19 0%, #091a30 55%, #071426 100%);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(5, 13, 25, .88); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #08172a, #0b2140);
    border-right: 1px solid rgba(120, 170, 230, .18);
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
.brand {
    color: #ffffff; font-size: 1.05rem; font-weight: 800;
    letter-spacing: .16em; text-transform: uppercase;
}
.brand span { color: #42baff; }
.hero {
    border: 1px solid rgba(128, 174, 232, .22);
    border-radius: 24px;
    padding: 34px 38px;
    background:
      linear-gradient(105deg, rgba(8, 24, 46, .96) 0%, rgba(13, 43, 82, .90) 58%, rgba(51, 39, 105, .78) 100%);
    box-shadow: 0 18px 60px rgba(0,0,0,.28);
    position: relative; overflow: hidden;
}
.hero:after {
    content: "▶"; position: absolute; right: 42px; top: 4px;
    font-size: 9rem; color: rgba(255,255,255,.045);
}
.eyebrow {
    color: #69caff; font-size: .78rem; font-weight: 800;
    letter-spacing: .18em; text-transform: uppercase;
}
.hero h1 { color: white; font-size: clamp(2rem, 4vw, 3.25rem); margin: 8px 0 10px; }
.hero p { color: #d4dfef; max-width: 690px; font-size: 1.02rem; line-height: 1.7; }
.pill {
    display: inline-block; border: 1px solid rgba(105,202,255,.42);
    color: #9bdcff; background: rgba(44,148,218,.12);
    border-radius: 999px; padding: 6px 12px; font-size: .78rem; margin-right: 7px;
}
.section-title { color: white; font-size: 1.35rem; font-weight: 800; margin: 22px 0 5px; }
.section-sub { color: #aebbd0; margin-bottom: 18px; }
.panel {
    background: rgba(10, 28, 51, .82);
    border: 1px solid rgba(128, 174, 232, .20);
    border-radius: 18px; padding: 22px;
}
.metric {
    background: rgba(16, 43, 75, .8);
    border: 1px solid rgba(128,174,232,.2);
    border-radius: 16px; padding: 16px 18px;
}
.metric-label { color: #aebbd0; font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; }
.metric-value { color: white; font-size: 1.45rem; font-weight: 800; margin-top: 5px; }
.stTextInput label, .stTextArea label { color: #eaf2ff !important; font-weight: 600 !important; }
.stTextInput input, .stTextArea textarea {
    background: #102743 !important; color: white !important;
    border: 1px solid #29496e !important; border-radius: 11px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #45bfff !important; box-shadow: 0 0 0 1px #45bfff !important;
}
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg, #168eea, #7655df) !important;
    color: white !important; border: 0 !important; border-radius: 11px !important;
    font-weight: 800 !important; padding: .72rem 1.2rem !important;
    min-height: 48px;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    filter: brightness(1.12); border: 0 !important;
}
div[data-testid="stAlert"] { border-radius: 14px; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    model = joblib.load("random_forest_model.joblib")
    return vectorizer, model

vectorizer, model = load_artifacts()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<div class="brand">DISNEY<span>+</span> LAB</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Content Intelligence")
    st.write("Klasifikasi jenis konten berdasarkan informasi teks.")
    st.markdown("---")
    st.markdown("**Model yang digunakan**")
    st.caption("TF-IDF + Random Forest")
    st.markdown("**Kelas prediksi**")
    st.markdown("- 🎬 Movie")
    st.markdown("- 📺 TV Show")
    st.markdown("---")
    st.caption("Proyek Machine Learning • Disney+ Dataset")

# ---------- Hero ----------
st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine Learning Project</div>
  <h1>Discover the type<br>of your next story.</h1>
  <p>
    Aplikasi klasifikasi konten Disney+ yang memprediksi apakah sebuah judul
    termasuk <b>Movie</b> atau <b>TV Show</b> berdasarkan genre, deskripsi,
    pemeran, dan sutradara.
  </p>
  <span class="pill">TF-IDF</span>
  <span class="pill">Random Forest</span>
  <span class="pill">Text Classification</span>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">Content Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="section-sub">Masukkan informasi konten untuk melihat hasil prediksi model.</div>', unsafe_allow_html=True)

left, right = st.columns([1.35, 0.85], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    with st.form("prediction_form", clear_on_submit=False):
        genres = st.text_input(
            "Genre / kategori",
            placeholder="Contoh: Animation, Family, Comedy"
        )
        description = st.text_area(
            "Deskripsi konten",
            placeholder="Tuliskan ringkasan cerita atau deskripsi konten...",
            height=150
        )
        cast = st.text_input(
            "Pemeran (opsional)",
            placeholder="Contoh: Chris Evans, Robert Downey Jr."
        )
        director = st.text_input(
            "Sutradara (opsional)",
            placeholder="Masukkan nama sutradara"
        )
        submitted = st.form_submit_button(" ✨  ANALISIS JENIS KONTEN", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="panel">
      <div class="eyebrow">How it works</div>
      <h3 style="color:white;margin-top:8px">From text to prediction</h3>
      <p style="color:#aebbd0;line-height:1.65">
        Informasi konten diubah menjadi fitur numerik menggunakan TF-IDF,
        kemudian diproses oleh model Random Forest untuk menentukan kelas.
      </p>
      <hr style="border-color:rgba(128,174,232,.2)">
      <div style="color:#dce9fb;font-weight:700;margin-bottom:8px">Output klasifikasi</div>
      <div style="font-size:1.05rem;color:#69caff">🎬 Movie</div>
      <div style="font-size:1.05rem;color:#b99aff;margin-top:6px">📺 TV Show</div>
    </div>
    """, unsafe_allow_html=True)

if submitted:
    if not genres.strip() and not description.strip():
        st.warning("Isi minimal genre atau deskripsi sebelum melakukan prediksi.")
    else:
        combined = f"{genres} {description} {cast} {director}".lower()
        combined = re.sub(r"[^a-z0-9\s]", " ", combined)
        combined = re.sub(r"\s+", " ", combined).strip()
        features = vectorizer.transform([combined])
        prediction = model.predict(features)[0]

        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        if prediction == "Movie":
            st.success("🎬  Prediksi model: MOVIE")
        else:
            st.info("📺  Prediksi model: TV SHOW")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            class_probs = dict(zip(model.classes_, probabilities))
            cols = st.columns(len(model.classes_))
            for col, label in zip(cols, model.classes_):
                with col:
                    st.markdown(
                        f'<div class="metric"><div class="metric-label">{label}</div>'
                        f'<div class="metric-value">{class_probs[label] * 100:.2f}%</div></div>',
                        unsafe_allow_html=True
                    )
            st.caption("Probabilitas merupakan estimasi model, bukan tingkat kepastian mutlak.")

st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#8194ae;font-size:.82rem">'
    'DISNEY+ CONTENT CLASSIFIER · Educational Machine Learning Demo</p>',
    unsafe_allow_html=True
)
