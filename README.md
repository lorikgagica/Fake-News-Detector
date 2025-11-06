# Fake News Detector

A simple Python project to detect fake news articles using Natural Language Processing (NLP) and Machine Learning.

---

## 🚀 Features

- Downloads a dataset of real and fake news.
- Cleans and preprocesses text (lowercase, punctuation removal, stopword filtering).
- Converts news text to TF-IDF features.
- Trains and evaluates a logistic regression classifier.
- Predicts if custom input news text is **REAL** or **FAKE**.

---

## 🛠 Requirements

- Python 3.7+
- [pandas](https://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/)
- [nltk](https://www.nltk.org/)

Install dependencies with:
`pip install pandas scikit-learn nltk`

---

## ⚡️ Usage

1. Clone or download this repo.
2. Run: `python news.py`
3. The script prints model accuracy and a classification report.
4. To predict your own news headline, edit this at the end of `news.py`:
news = "Your headline here"
print(f"Prediction: {predict_news(news)}")

---

## 📝 Notes

- The first run may be slow (cleans a large dataset; tokenization can take time).
- To speed up, pre-clean the dataset and read that file on subsequent runs.
- If you see NLTK errors, try:  
import nltk
nltk.download("punkt")
nltk.download("stopwords")

---

## 🧑‍💼 License

MIT License

---
