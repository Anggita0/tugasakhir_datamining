import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

print("1. Membaca dataset preprocessing...")

df = pd.read_csv("cleaned_news.csv")

print("Jumlah data:", df.shape)

print("\n2. Proses TF-IDF...")

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(
    df["final_text"]
)

print("Shape TF-IDF:")
print(X.shape)

# ubah ke dataframe
tfidf_df = pd.DataFrame(
    X.toarray(),
    columns=vectorizer.get_feature_names_out()
)

# simpan
tfidf_df.to_csv(
    "tfidf_news.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n3. TF-IDF berhasil disimpan")
print("Ukuran dataset TF-IDF:", tfidf_df.shape)

print("\nContoh 5 fitur pertama:")
print(tfidf_df.iloc[:5, :5])

print("\n20 fitur dengan bobot tertinggi pada dokumen pertama:")

print(
    tfidf_df.iloc[0]
    .sort_values(ascending=False)
    .head(20)
)