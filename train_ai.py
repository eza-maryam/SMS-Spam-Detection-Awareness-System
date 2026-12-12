import os
import re
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data():
    tab_file = os.path.join(DATA_DIR, "SMSSpamCollection")
    csv_file = os.path.join(DATA_DIR, "spam.csv")
    if os.path.exists(tab_file):
        df = pd.read_csv(tab_file, sep="\t", header=None, names=["label", "message"], encoding="utf-8")
        return df, "SMSSpamCollection"
    elif os.path.exists(csv_file):
        df = pd.read_csv(csv_file, encoding="latin-1").iloc[:, :2]
        df.columns = ["label", "message"]
        return df, "spam.csv"
    else:
        raise FileNotFoundError(f"Dataset file not found in: {DATA_DIR}")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df, source = load_data()
print("Dataset loaded:", source, "| Total rows:", len(df))
print("Missing values:\n", df.isnull().sum().to_dict())
print("Duplicate rows:", int(df.duplicated().sum()))

df = df.dropna(subset=["label", "message"]).copy()
df["label"] = df["label"].str.strip().str.lower()
df = df[df["label"].isin(["ham", "spam"])].drop_duplicates(subset=["label", "message"]).reset_index(drop=True)
df["clean_text"] = df["message"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

print("Clean rows:", len(df))
print("Counts:\n", df["label"].value_counts().to_dict())

X = df["clean_text"]
y = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
}

results = {}
trained = {}

for name, clf in models.items():
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(X_test_vec)
    results[name] = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "spam_precision": round(float(precision_score(y_test, preds, pos_label=1)), 4),
        "spam_recall": round(float(recall_score(y_test, preds, pos_label=1)), 4),
        "spam_f1": round(float(f1_score(y_test, preds, pos_label=1)), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    trained[name] = clf
    print(f"\n=== {name} ===")
    print(results[name])
    print(classification_report(y_test, preds, target_names=["Ham", "Spam"]))

best_name = max(results, key=lambda k: results[k]["spam_f1"])
joblib.dump(trained[best_name], os.path.join(MODELS_DIR, "spam_model.joblib"))
joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))

with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump({"best_model": best_name, "results": results}, f, indent=2)

print("\nBEST MODEL SAVED:", best_name)