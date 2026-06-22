# import pandas as pd
# import matplotlib.pyplot as plt

# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.model_selection import train_test_split
# from sklearn.naive_bayes import MultinomialNB

# from sklearn.metrics import (
#     accuracy_score,
#     classification_report,
#     confusion_matrix,
#     ConfusionMatrixDisplay
# )

# # =========================
# # LOAD DATA
# # =========================

# print("1. Membaca dataset...")

# df = pd.read_csv("cleaned_news.csv")

# print("Jumlah data:", df.shape)

# # =========================
# # TF-IDF
# # =========================

# print("\n2. TF-IDF Vectorization...")

# tfidf = TfidfVectorizer()

# X = tfidf.fit_transform(df["final_text"])
# y = df["label"]

# print("Shape TF-IDF:")
# print(X.shape)

# # =========================
# # SPLIT DATA
# # =========================

# print("\n3. Split Train-Test...")

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# print("Data Train :", X_train.shape[0])
# print("Data Test  :", X_test.shape[0])

# # =========================
# # TRAINING MODEL
# # =========================

# print("\n4. Training Naive Bayes...")

# model = MultinomialNB()

# model.fit(X_train, y_train)

# print("Training selesai")

# # =========================
# # PREDIKSI
# # =========================

# print("\n5. Prediksi data test...")

# y_pred = model.predict(X_test)

# # =========================
# # EVALUASI
# # =========================

# print("\n===== HASIL EVALUASI =====")

# accuracy = accuracy_score(y_test, y_pred)

# print(f"\nAccuracy : {accuracy:.4f}")

# print("\nClassification Report:")
# print(
#     classification_report(
#         y_test,
#         y_pred
#     )
# )

# # =========================
# # CONFUSION MATRIX
# # =========================

# cm = confusion_matrix(y_test, y_pred)

# print("\nConfusion Matrix:")
# print(cm)

# # =========================
# # VISUALISASI
# # =========================

# disp = ConfusionMatrixDisplay(
#     confusion_matrix=cm,
#     display_labels=model.classes_
# )

# disp.plot()

# plt.title("Confusion Matrix Naive Bayes")

# plt.show()

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

df = pd.read_csv("cleaned_news.csv")

X = df["final_text"]
y = df["label"]

vectorizer = TfidfVectorizer()

X_tfidf = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = MultinomialNB()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("Accuracy:",
    accuracy_score(y_test, y_pred))

print(classification_report(
    y_test,
    y_pred
))

print(confusion_matrix(
    y_test,
    y_pred
))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot()

plt.title("Confusion Matrix Naive Bayes")

plt.show()