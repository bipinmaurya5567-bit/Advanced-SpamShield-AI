"""
app/streamlit_app.py
────────────────────
Streamlit frontend for the Spam Message Classifier.
Run: streamlit run app/streamlit_app.py
"""

import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Message Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* === GLOBAL === */
html, body { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: linear-gradient(135deg, #0d0221 0%, #1a0533 35%, #0d1b4b 70%, #0a2a1a 100%) !important;
}

/* === FORCE WHITE TEXT EVERYWHERE === */
h1, h2, h3, h4, h5, h6, p, span, label, div,
.stMarkdown, .stMarkdown p, .stMarkdown li,
[data-testid="stMarkdownContainer"] *,
[data-testid="stText"], .element-container,
.stAlert p, .stCaption {
    color: #ffffff !important;
}

/* === SIDEBAR === */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #130030 0%, #060621 100%) !important;
    border-right: 2px solid rgba(167,139,250,0.3) !important;
}
[data-testid="stSidebar"] * { color: #ffffff !important; }
[data-testid="stSidebar"] h2 { color: #c4b5fd !important; font-weight: 800 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(167,139,250,0.25) !important; }

/* === SELECTBOX === */
[data-testid="stSelectbox"] label { color: #e2e8f0 !important; font-weight: 600 !important; font-size: 0.95rem !important; }
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.08) !important;
    border: 2px solid rgba(139,92,246,0.6) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
}

/* === TEXT AREA === */
[data-testid="stTextArea"] label { color: #e2e8f0 !important; font-weight: 600 !important; font-size: 1rem !important; }
.stTextArea textarea {
    background: rgba(15,5,40,0.7) !important;
    border: 2px solid rgba(139,92,246,0.6) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-size: 1rem !important;
    line-height: 1.6 !important;
}
.stTextArea textarea::placeholder { color: rgba(255,255,255,0.4) !important; }
.stTextArea textarea:focus {
    border-color: #a78bfa !important;
    box-shadow: 0 0 0 3px rgba(167,139,250,0.25) !important;
    outline: none !important;
}

/* === PRIMARY BUTTON === */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7c3aed 0%, #4f46e5 60%, #0ea5e9 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    border: none !important;
    border-radius: 12px !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 4px 24px rgba(124,58,237,0.55) !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(124,58,237,0.8) !important;
}
.stButton > button { color: #ffffff !important; }

/* === TABS === */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 14px !important;
    padding: 5px !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: rgba(255,255,255,0.65) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    padding: 8px 18px !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* === METRICS === */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(139,92,246,0.35) !important;
    border-radius: 14px !important;
    padding: 18px !important;
}
[data-testid="stMetricValue"] > div { color: #c4b5fd !important; font-size: 1.9rem !important; font-weight: 800 !important; }
[data-testid="stMetricLabel"] { color: #e2e8f0 !important; font-weight: 500 !important; }
[data-testid="stMetricDelta"] { color: #34d399 !important; }

/* === ALERTS === */
[data-testid="stInfo"] { background: rgba(14,165,233,0.12) !important; border-left: 4px solid #0ea5e9 !important; border-radius: 8px !important; }
[data-testid="stInfo"] * { color: #bae6fd !important; }
[data-testid="stWarning"] { background: rgba(245,158,11,0.12) !important; border-left: 4px solid #f59e0b !important; border-radius: 8px !important; }
[data-testid="stWarning"] * { color: #fde68a !important; }
[data-testid="stError"] { background: rgba(239,68,68,0.14) !important; border-left: 4px solid #ef4444 !important; border-radius: 8px !important; }
[data-testid="stError"] * { color: #fecaca !important; }
[data-testid="stSuccess"] { background: rgba(52,211,153,0.12) !important; border-left: 4px solid #34d399 !important; border-radius: 8px !important; }
[data-testid="stSuccess"] * { color: #a7f3d0 !important; }

/* === EXPANDER === */
[data-testid="stExpander"] { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(139,92,246,0.25) !important; border-radius: 10px !important; }
[data-testid="stExpander"] summary { color: #c4b5fd !important; font-weight: 600 !important; }
[data-testid="stExpander"] summary * { color: #c4b5fd !important; }

/* === CODE === */
.stCode, code, pre { background: rgba(0,0,0,0.5) !important; color: #86efac !important; border: 1px solid rgba(52,211,153,0.2) !important; border-radius: 8px !important; }

/* === DATAFRAME === */
[data-testid="stDataFrame"] { border: 1px solid rgba(139,92,246,0.3) !important; border-radius: 12px !important; overflow: hidden !important; }

/* === DOWNLOAD BUTTON === */
[data-testid="stDownloadButton"] button { background: linear-gradient(135deg, #059669, #0d9488) !important; color: #ffffff !important; border: none !important; border-radius: 10px !important; font-weight: 600 !important; }

/* === RESULT BADGES === */
.spam-badge {
    background: linear-gradient(135deg, #dc2626, #b91c1c);
    color: #ffffff !important;
    padding: 14px 36px;
    border-radius: 50px;
    font-size: 1.4rem;
    font-weight: 800;
    display: inline-block;
    box-shadow: 0 0 30px rgba(220,38,38,0.5), 0 4px 16px rgba(0,0,0,0.4);
    letter-spacing: 1px;
    animation: pulse-badge 1.8s ease-in-out infinite;
}
.ham-badge {
    background: linear-gradient(135deg, #059669, #0d9488);
    color: #ffffff !important;
    padding: 14px 36px;
    border-radius: 50px;
    font-size: 1.4rem;
    font-weight: 800;
    display: inline-block;
    box-shadow: 0 0 30px rgba(5,150,105,0.5), 0 4px 16px rgba(0,0,0,0.4);
    letter-spacing: 1px;
    animation: pulse-badge 1.8s ease-in-out infinite;
}
@keyframes pulse-badge {
    0%, 100% { transform: scale(1); }
    50%       { transform: scale(1.04); }
}

/* === TOKEN CHIPS === */
.token-chip {
    display: inline-block;
    background: rgba(124,58,237,0.25);
    border: 1px solid rgba(167,139,250,0.55);
    color: #c4b5fd !important;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 3px;
    font-size: 0.83rem;
    font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Spam Classifier")
    st.markdown("---")
    st.markdown("**6 AI Models**")
    st.markdown("• Naive Bayes\n• Logistic Regression\n• SVM\n• LSTM\n• DistilBERT\n• Multilingual BERT")
    st.markdown("---")
    st.markdown("**40+ Languages Supported**")
    st.markdown("Auto-detection & translation enabled")
    st.markdown("---")
    st.caption("v1.0.0 | SQLite + FastAPI + HuggingFace")

# ── Helper: safe imports ──────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_dataset():
    data_path = ROOT / "data" / "spam.csv"
    if not data_path.exists():
        return None
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(data_path, encoding=enc)
            df.columns = df.columns.str.lower().str.strip()
            text_col = next((c for c in df.columns if c in ("text","message","sms","v2")), df.columns[-1])
            label_col = next((c for c in df.columns if c in ("label","class","v1","category")), df.columns[0])
            df = df[[text_col, label_col]].rename(columns={text_col:"text", label_col:"label"})
            df["label"] = df["label"].str.lower().str.strip()
            df["msg_length"] = df["text"].str.len()
            return df.dropna()
        except Exception:
            continue
    return None

def get_db_predictions():
    try:
        from database.db import get_all_predictions
        return pd.DataFrame(get_all_predictions())
    except Exception:
        return pd.DataFrame()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(["🔍 Classifier", "📊 Model Performance", "📈 Prediction History", "🌐 Language Analytics", "📝 Dataset Explorer"])

# ═══════════════════════════════════════════════════
# TAB 1 — Classifier
# ═══════════════════════════════════════════════════
with tabs[0]:
    st.markdown("## 🔍 Spam Message Classifier")
    st.markdown("Classify any message in **40+ languages** using state-of-the-art AI models.")

    col1, col2 = st.columns([2, 1])

    with col2:
        st.markdown("### ⚙️ Settings")
        try:
            from src.predict import get_available_models
            model_options = get_available_models()
        except Exception:
            model_options = ["Naive Bayes","Logistic Regression","SVM","LSTM","DistilBERT","Multilingual BERT"]

        selected_model = st.selectbox("🤖 Select Model", model_options, key="model_sel")

        st.markdown("#### 🌏 Sample Non-English Spam")
        lang_samples = {
            "None": "",
            "🇮🇳 Hindi": "बधाई हो! आपने ₹50,000 जीते हैं। अभी क्लिक करें!",
            "🇪🇸 Spanish": "¡Felicitaciones! Ha ganado €10,000. Haga clic ahora.",
            "🇫🇷 French": "Félicitations! Vous avez gagné un iPhone gratuit!",
            "🇩🇪 German": "Herzlichen Glückwunsch! Sie haben €5.000 gewonnen!",
            "🇨🇳 Chinese": "恭喜您！您赢得了¥10,000奖励。立即点击领取！",
            "🇯🇵 Japanese": "おめでとうございます！¥100,000を獲得しました！",
        }
        sample_choice = st.selectbox("Load sample", list(lang_samples.keys()))
        sample_text = lang_samples[sample_choice]

    with col1:
        st.markdown("### ✍️ Enter Message")
        default = sample_text if sample_choice != "None" else "Congratulations! You've won a FREE iPhone. Click here to claim your prize NOW!"
        user_input = st.text_area("Message text", value=default, height=160, key="msg_input",
                                   placeholder="Type or paste any message here...")

        classify_btn = st.button("🚀 Classify Message", type="primary", use_container_width=True)

    if classify_btn and user_input.strip():
        with st.spinner("🔄 Analyzing message..."):
            try:
                from src.predict import predict
                result = predict(text=user_input, model_name=selected_model, save_to_db=True)

                st.markdown("---")
                rc1, rc2, rc3 = st.columns(3)
                with rc1:
                    badge = '<div class="spam-badge">🔴 SPAM</div>' if result.label == "spam" else '<div class="ham-badge">🟢 HAM</div>'
                    st.markdown(f"**Verdict**<br>{badge}", unsafe_allow_html=True)
                with rc2:
                    st.metric("Confidence", f"{result.confidence:.1%}")
                with rc3:
                    st.metric("Inference Time", f"{result.inference_time_ms:.1f} ms")

                # Confidence bar
                color = "#ff416c" if result.label == "spam" else "#38ef7d"
                pct = int(result.confidence * 100)
                st.markdown(f"""
                <div style='margin:16px 0 8px 0;font-weight:600'>Confidence Score</div>
                <div style='background:rgba(255,255,255,0.1);border-radius:30px;height:24px;overflow:hidden'>
                  <div style='background:linear-gradient(90deg,{color},{color}99);width:{pct}%;height:100%;
                  border-radius:30px;display:flex;align-items:center;justify-content:center;
                  color:white;font-weight:700;font-size:13px;transition:width 1s ease'>{pct}%</div>
                </div>""", unsafe_allow_html=True)

                # Language info
                if result.was_translated:
                    st.info(f"{result.language_flag} **{result.detected_language}** detected → translated to English")
                    st.markdown(f"**Translated:** _{result.translated_message}_")
                else:
                    st.success(f"{result.language_flag} Language: **{result.detected_language}**")

                # Token highlights
                if result.token_highlights:
                    st.markdown("#### 🎯 Spam Trigger Words")
                    chips = " ".join(
                        f'<span class="token-chip">{t} ({w:.3f})</span>'
                        for t, w in result.token_highlights[:15]
                    )
                    st.markdown(chips, unsafe_allow_html=True)

                # Cleaned text
                with st.expander("🔬 Preprocessed Text"):
                    st.code(result.cleaned_message, language=None)

            except FileNotFoundError:
                st.error("⚠️ Models not trained yet. Run `python src/train.py` first.")
            except Exception as e:
                st.error(f"Error: {e}")

    elif classify_btn:
        st.warning("Please enter a message first.")

# ═══════════════════════════════════════════════════
# TAB 2 — Model Performance
# ═══════════════════════════════════════════════════
with tabs[1]:
    st.markdown("## 📊 Model Performance")

    @st.cache_data(ttl=300, show_spinner=False)
    def get_eval_results():
        try:
            df = load_dataset()
            if df is None:
                return None
            from src.preprocess import preprocess_dataframe
            df = preprocess_dataframe(df)
            from src.evaluate import evaluate_all_models
            return evaluate_all_models(df)
        except Exception as e:
            return str(e)

    with st.spinner("Loading evaluation results..."):
        eval_results = get_eval_results()

    if eval_results is None:
        st.warning("Dataset not found. Add `data/spam.csv` and run `python src/train.py`.")
    elif isinstance(eval_results, str):
        st.error(f"Evaluation error: {eval_results}")
    elif not eval_results:
        st.warning("No trained models found. Run `python src/train.py` first.")
    else:
        from src.evaluate import (
            plot_metrics_comparison, plot_roc_curves,
            plot_confusion_matrix, build_comparison_table, best_model_recommendation,
        )
        # Metrics bar chart
        st.plotly_chart(plot_metrics_comparison(eval_results), use_container_width=True)

        # ROC curves
        st.plotly_chart(plot_roc_curves(eval_results), use_container_width=True)

        # Confusion matrix picker
        model_names = [r["name"] for r in eval_results]
        sel = st.selectbox("View Confusion Matrix for:", model_names, key="cm_sel")
        sel_result = next(r for r in eval_results if r["name"] == sel)
        st.plotly_chart(plot_confusion_matrix(sel_result), use_container_width=True)

        # Comparison table
        st.markdown("### 📋 Full Comparison Table")
        tbl = build_comparison_table(eval_results)
        st.dataframe(tbl, use_container_width=True)

        # Recommendation
        st.markdown("### 🏆 Best Model Recommendation")
        st.markdown(best_model_recommendation(eval_results))

# ═══════════════════════════════════════════════════
# TAB 3 — Prediction History
# ═══════════════════════════════════════════════════
with tabs[2]:
    st.markdown("## 📈 Prediction History Dashboard")

    df_hist = get_db_predictions()

    if df_hist.empty:
        st.info("No predictions yet. Classify some messages in the Classifier tab!")
    else:
        df_hist["timestamp"] = pd.to_datetime(df_hist["timestamp"], errors="coerce")

        # Filters
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            label_filter = st.selectbox("Filter by Label", ["All", "spam", "ham"], key="hist_label")
        with fc2:
            model_filter = st.selectbox("Filter by Model", ["All"] + list(df_hist["model_used"].unique()), key="hist_model")
        with fc3:
            if df_hist["timestamp"].notna().any():
                min_d = df_hist["timestamp"].min().date()
                max_d = df_hist["timestamp"].max().date()
                date_range = st.date_input("Date Range", [min_d, max_d], key="hist_date")
            else:
                date_range = []

        fdf = df_hist.copy()
        if label_filter != "All":
            fdf = fdf[fdf["label"] == label_filter]
        if model_filter != "All":
            fdf = fdf[fdf["model_used"] == model_filter]
        if len(date_range) == 2:
            fdf = fdf[
                (fdf["timestamp"].dt.date >= date_range[0]) &
                (fdf["timestamp"].dt.date <= date_range[1])
            ]

        # Stats row
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total", len(fdf))
        s2.metric("Spam", (fdf["label"]=="spam").sum())
        s3.metric("Ham", (fdf["label"]=="ham").sum())
        s4.metric("Models Used", fdf["model_used"].nunique())

        # Charts
        ch1, ch2 = st.columns(2)
        with ch1:
            pie = px.pie(fdf, names="label", title="Spam vs Ham Distribution",
                         color="label", color_discrete_map={"spam":"#ff416c","ham":"#38ef7d"},
                         template="plotly_dark")
            st.plotly_chart(pie, use_container_width=True)

        with ch2:
            model_counts = fdf["model_used"].value_counts().reset_index()
            model_counts.columns = ["model","count"]
            bar = px.bar(model_counts, x="model", y="count", title="Model Usage",
                         color="count", color_continuous_scale="Viridis", template="plotly_dark")
            st.plotly_chart(bar, use_container_width=True)

        # Timeline
        if fdf["timestamp"].notna().any():
            daily = fdf.groupby(fdf["timestamp"].dt.date).size().reset_index(name="count")
            daily.columns = ["date","count"]
            line = px.line(daily, x="date", y="count", title="Predictions Over Time",
                           template="plotly_dark", markers=True,
                           color_discrete_sequence=["#6366f1"])
            st.plotly_chart(line, use_container_width=True)

        # Table
        st.markdown("### 📋 Prediction Log")
        display_cols = [c for c in ["timestamp","original_message","detected_language","label","confidence","model_used"]
                        if c in fdf.columns]
        st.dataframe(fdf[display_cols].head(200), use_container_width=True)

        # Export
        csv_str = fdf.to_csv(index=False)
        st.download_button("⬇️ Export to CSV", data=csv_str, file_name="predictions.csv",
                           mime="text/csv", type="primary")

        # Clear
        if st.button("🗑️ Clear History", type="secondary"):
            try:
                from database.db import clear_history
                n = clear_history()
                st.success(f"Cleared {n} records.")
                st.rerun()
            except Exception as e:
                st.error(str(e))

# ═══════════════════════════════════════════════════
# TAB 4 — Language Analytics
# ═══════════════════════════════════════════════════
with tabs[3]:
    st.markdown("## 🌐 Language Analytics")

    df_lang = get_db_predictions()

    if df_lang.empty:
        st.info("No predictions yet. Classify some multilingual messages to see analytics!")
    else:
        # Language distribution pie
        lang_counts = df_lang["detected_language"].value_counts().reset_index()
        lang_counts.columns = ["language", "count"]
        pie_lang = px.pie(lang_counts, names="language", values="count",
                          title="Language Distribution of Classified Messages",
                          template="plotly_dark", hole=0.4)
        st.plotly_chart(pie_lang, use_container_width=True)

        # Spam rate per language
        lang_spam = df_lang.groupby("detected_language").apply(
            lambda x: pd.Series({
                "total": len(x),
                "spam": (x["label"] == "spam").sum(),
                "spam_rate": round((x["label"] == "spam").mean() * 100, 1)
            })
        ).reset_index()

        bar_lang = px.bar(lang_spam.sort_values("spam_rate", ascending=False),
                          x="detected_language", y="spam_rate",
                          title="Spam Rate per Language (%)",
                          color="spam_rate", color_continuous_scale="Reds",
                          template="plotly_dark")
        bar_lang.update_layout(xaxis_title="Language", yaxis_title="Spam Rate (%)")
        st.plotly_chart(bar_lang, use_container_width=True)

        # Summary table
        st.markdown("### 📋 Language Summary Table")
        lang_spam.columns = ["Language","Total Messages","Spam Count","Spam Rate (%)"]
        st.dataframe(lang_spam.sort_values("Spam Rate (%)", ascending=False), use_container_width=True)

# ═══════════════════════════════════════════════════
# TAB 5 — Dataset Explorer
# ═══════════════════════════════════════════════════
with tabs[4]:
    st.markdown("## 📝 Dataset Explorer")

    df_raw = load_dataset()

    if df_raw is None:
        st.warning("Dataset not found. Please add `data/spam.csv`.")
        st.markdown("""
**How to get the dataset:**
1. Download from [Kaggle SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
2. Save as `data/spam.csv`
3. Refresh this page
        """)
    else:
        # Stats
        total = len(df_raw)
        spam_n = (df_raw["label"] == "spam").sum()
        ham_n = total - spam_n

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Messages", f"{total:,}")
        d2.metric("Spam", f"{spam_n:,}", f"{spam_n/total:.1%}")
        d3.metric("Ham", f"{ham_n:,}", f"{ham_n/total:.1%}")
        d4.metric("Avg Length", f"{df_raw['msg_length'].mean():.0f} chars")

        # Length distribution
        fig_len = px.histogram(df_raw, x="msg_length", color="label",
                               color_discrete_map={"spam":"#ff416c","ham":"#38ef7d"},
                               title="Message Length Distribution",
                               nbins=60, barmode="overlay",
                               template="plotly_dark", opacity=0.75)
        fig_len.update_layout(xaxis_title="Message Length (chars)", yaxis_title="Count")
        st.plotly_chart(fig_len, use_container_width=True)

        # Top words
        from collections import Counter
        import re

        def top_words(texts, n=20):
            words = []
            for t in texts:
                words.extend(re.findall(r'\b[a-zA-Z]{3,}\b', str(t).lower()))
            stop = {"the","and","for","you","your","this","that","are","was","will",
                    "have","with","from","our","all","can","not","but","its","we","to","in","is","it","of","a"}
            return Counter(w for w in words if w not in stop).most_common(n)

        spam_words = top_words(df_raw[df_raw["label"]=="spam"]["text"])
        ham_words = top_words(df_raw[df_raw["label"]=="ham"]["text"])

        wc1, wc2 = st.columns(2)
        with wc1:
            sw_df = pd.DataFrame(spam_words, columns=["word","count"])
            fig_sw = px.bar(sw_df, x="count", y="word", orientation="h",
                            title="🔴 Top 20 Spam Words", color="count",
                            color_continuous_scale="Reds", template="plotly_dark")
            fig_sw.update_layout(yaxis={"categoryorder":"total ascending"}, height=500)
            st.plotly_chart(fig_sw, use_container_width=True)

        with wc2:
            hw_df = pd.DataFrame(ham_words, columns=["word","count"])
            fig_hw = px.bar(hw_df, x="count", y="word", orientation="h",
                            title="🟢 Top 20 Ham Words", color="count",
                            color_continuous_scale="Greens", template="plotly_dark")
            fig_hw.update_layout(yaxis={"categoryorder":"total ascending"}, height=500)
            st.plotly_chart(fig_hw, use_container_width=True)

        # Sample messages
        st.markdown("### 🔴 10 Random Spam Messages")
        spam_sample = df_raw[df_raw["label"]=="spam"].sample(min(10, spam_n), random_state=42)
        st.dataframe(spam_sample[["text","msg_length"]].reset_index(drop=True), use_container_width=True)

        st.markdown("### 🟢 10 Random Ham Messages")
        ham_sample = df_raw[df_raw["label"]=="ham"].sample(min(10, ham_n), random_state=42)
        st.dataframe(ham_sample[["text","msg_length"]].reset_index(drop=True), use_container_width=True)
