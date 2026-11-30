import os
import re
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

#Task 1

ZIP_PATH = "sentiment+labelled+sentences.zip"
EXTRACT_DIR = "extracted_sentiment_data"

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(EXTRACT_DIR)

review_files = {
    "amazon": "amazon_cells_labelled.txt",
    "imdb": "imdb_labelled.txt",
    "yelp": "yelp_labelled.txt",
}

dfs = []
for root, _, files in os.walk(EXTRACT_DIR):
    if "__MACOSX" in root:
        continue
    for source_name, target_filename in review_files.items():
        if target_filename in files:
            file_path = os.path.join(root, target_filename)
            temp_df = pd.read_csv(
                file_path,
                sep="\t",
                header=None,
                names=["review", "sentiment"],
                quoting=3,
            )
            temp_df["source"] = source_name
            dfs.append(temp_df)

df = pd.concat(dfs, ignore_index=True)
df.dropna(subset=["review", "sentiment"], inplace=True)
df["sentiment"] = df["sentiment"].astype(int)

print("Dataset shape:", df.shape)
print("Sentiment distribution:\n", df["sentiment"].value_counts())
print("\nFirst 5 rows:\n", df.head())


#Task 2

def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["review"].apply(preprocess_text)

print("\n--- Original vs. Preprocessed Text ---")
for i in range(5):
    print(f"[{i}] Original : {df.loc[i, 'review']}")
    print(f"    Cleaned  : {df.loc[i, 'clean_text']}\n")


#Task 3

print("--- Positive Examples (sentiment = 1) ---")
for text in df[df["sentiment"] == 1]["clean_text"].head(5):
    print("  +", text)

print("\n--- Negative Examples (sentiment = 0) ---")
for text in df[df["sentiment"] == 0]["clean_text"].head(5):
    print("  -", text)

def get_top_words(series, top_n=15):
    vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS))
    matrix = vec.fit_transform(series)
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    words = np.array(vec.get_feature_names_out())
    top_idx = counts.argsort()[::-1][:top_n]
    return pd.DataFrame({"word": words[top_idx], "count": counts[top_idx]})

top_pos = get_top_words(df[df["sentiment"] == 1]["clean_text"], top_n=15)
top_neg = get_top_words(df[df["sentiment"] == 0]["clean_text"], top_n=15)

print("\nTop 15 Words in Positive Reviews:\n", top_pos.to_string(index=False))
print("\nTop 15 Words in Negative Reviews:\n", top_neg.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.barplot(data=top_pos, x="count", y="word", ax=axes[0], palette="Greens_r")
axes[0].set_title("Top Words - Positive Reviews")
sns.barplot(data=top_neg, x="count", y="word", ax=axes[1], palette="Reds_r")
axes[1].set_title("Top Words - Negative Reviews")
plt.tight_layout()
plt.show()


#Task 4

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")


#Task 5

bow_vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2)
X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)

print("BoW matrix shape (train):", X_train_bow.shape)


#Task 6

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_bow, y_train)

svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_bow, y_train)


#Task 7

def evaluate_model(name, model, X_te, y_te):
    y_pred = model.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec = recall_score(y_te, y_pred, zero_division=0)
    f1 = f1_score(y_te, y_pred, zero_division=0)

    print(f"\n=== {name} Evaluation ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_te, y_pred, target_names=["Negative (0)", "Positive (1)"]))

    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

evaluate_model("Logistic Regression (BoW)", log_reg, X_test_bow, y_test)
evaluate_model("Linear SVM (BoW)", svm_model, X_test_bow, y_test)


#Task 8

new_sentences = [
    "The build quality is awesome and works right out of the box!",
    "Complete waste of money, it stopped working after two days.",
    "The food was decent, nothing extraordinary though.",
    "Terrible customer service and slow delivery.",
]

new_clean = [preprocess_text(s) for s in new_sentences]
new_bow = bow_vectorizer.transform(new_clean)

lr_preds = log_reg.predict(new_bow)
lr_probs = log_reg.predict_proba(new_bow)[:, 1]
svm_preds = svm_model.predict(new_bow)

print("\n=== New Sentence Predictions ===")
for raw, lr_p, prob, svm_p in zip(new_sentences, lr_preds, lr_probs, svm_preds):
    lr_label = "Positive" if lr_p == 1 else "Negative"
    svm_label = "Positive" if svm_p == 1 else "Negative"
    print(f"Sentence : \"{raw}\"")
    print(f"  -> LogReg: {lr_label} (P(pos)={prob:.2f}) | LinearSVC: {svm_label}")
