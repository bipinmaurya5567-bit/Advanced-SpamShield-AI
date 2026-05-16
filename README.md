# 🛡️ Advanced Spam Message Classifier

A production-ready, multi-model spam detection system with multilingual support, a beautiful Streamlit dashboard, and a FastAPI REST backend.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Download dataset
Download [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and save as `data/spam.csv`.

### 3. Train all models
```bash
python src/train.py
```

### 4. Launch the Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### 5. (Optional) Launch the FastAPI backend
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🤖 Models

| # | Model | Type | Notes |
|---|-------|------|-------|
| 1 | **Naive Bayes** | Classical ML | TF-IDF + MultinomialNB, fast baseline |
| 2 | **Logistic Regression** | Classical ML | TF-IDF, good accuracy/speed tradeoff |
| 3 | **SVM** | Classical ML | LinearSVC + Platt calibration |
| 4 | **LSTM** | Deep Learning | Bidirectional LSTM, Keras Embedding |
| 5 | **DistilBERT** | Transformer | Fine-tuned `distilbert-base-uncased` |
| 6 | **Multilingual BERT** | Transformer | `bert-base-multilingual-cased`, 100+ langs |

---

## 📂 Project Structure

```
spam-classifier/
├── data/
│   └── spam.csv                  # Dataset (download separately)
├── src/
│   ├── preprocess.py             # Text cleaning + TF-IDF
│   ├── train.py                  # Training pipeline (all 6 models)
│   ├── evaluate.py               # Metrics + Plotly charts
│   ├── predict.py                # Unified prediction interface
│   └── translator.py             # Language detection + translation
├── api/
│   └── main.py                   # FastAPI REST backend
├── app/
│   └── streamlit_app.py          # 5-tab Streamlit dashboard
├── database/
│   └── db.py                     # SQLite + SQLAlchemy ORM
├── models/
│   ├── tfidf.pkl
│   ├── naive_bayes.pkl
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   ├── lstm_model.keras
│   ├── lstm_tokenizer.pkl
│   ├── distilbert/               # HuggingFace fine-tuned model
│   └── mbert/                    # HuggingFace multilingual model
├── requirements.txt
└── README.md
```

---

## 🌐 Multi-Language Support

Automatically detects and translates 40+ languages before classification:

| Language | Sample Spam |
|----------|-------------|
| 🇮🇳 Hindi | बधाई हो! आपने ₹50,000 जीते हैं। अभी क्लिक करें! |
| 🇪🇸 Spanish | ¡Felicitaciones! Ha ganado €10,000. Haga clic ahora. |
| 🇫🇷 French | Félicitations! Vous avez gagné un iPhone gratuit! |
| 🇨🇳 Chinese | 恭喜您！您赢得了¥10,000奖励。立即点击领取！ |
| 🇯🇵 Japanese | おめでとう！¥100,000を獲得しました！ |

---

## 🔌 FastAPI Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Classify a message |
| `GET` | `/models` | List all 6 models |
| `GET` | `/health` | Health check |
| `GET` | `/history` | Prediction history (filterable) |
| `GET` | `/stats` | Aggregated analytics |
| `GET` | `/export` | Download history as CSV |
| `DELETE` | `/history` | Clear prediction history |

Interactive docs: `http://localhost:8000/docs`

---

## 📊 Dashboard Tabs

1. **🔍 Classifier** — Model selector, text input, result badge, confidence bar, token highlights, translation display
2. **📊 Model Performance** — Metrics comparison, ROC curves, confusion matrices, comparison table
3. **📈 Prediction History** — Filterable log, pie/line/bar charts, CSV export
4. **🌐 Language Analytics** — Language distribution, spam rate per language, summary table
5. **📝 Dataset Explorer** — Dataset stats, length distribution, top spam/ham words, sample messages

---

## 🗄️ Database Schema

```sql
CREATE TABLE predictions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    original_message  TEXT NOT NULL,
    translated_message TEXT,
    detected_language VARCHAR(64),
    cleaned_message   TEXT NOT NULL,
    label             VARCHAR(8) NOT NULL,   -- 'spam' | 'ham'
    confidence        FLOAT NOT NULL,
    model_used        VARCHAR(64) NOT NULL,
    timestamp         DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

---

## ⚙️ Tech Stack

- **ML**: scikit-learn (NB, LR, SVM) + TF-IDF
- **Deep Learning**: TensorFlow/Keras (Bidirectional LSTM)
- **Transformers**: HuggingFace (DistilBERT + mBERT)
- **NLP**: NLTK, langdetect, deep-translator
- **API**: FastAPI + Uvicorn
- **Frontend**: Streamlit + Plotly
- **Database**: SQLite + SQLAlchemy ORM

---

## 📝 License

MIT License — free to use, modify, and distribute.
