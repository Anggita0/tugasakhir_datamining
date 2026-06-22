import pandas as pd
import re

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# =========================
# LOAD DATASET
# =========================

print("1. Membaca dataset...")
df = pd.read_csv("okezone_news.csv")

# =========================
# GABUNGKAN TITLE + CONTENT
# =========================

df["text"] = df["title"] + " " + df["content"]
print("2. Text berhasil digabung")

# =========================
# CASE FOLDING
# =========================

df["text"] = df["text"].str.lower()
print("3. Case folding selesai")

# =========================
# CLEANING
# =========================

def cleaning(text):
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'www\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["clean_text"] = df["text"].apply(cleaning)
print("4. Cleaning selesai")

# =========================
# TOKENIZATION
# =========================

def tokenisasi(text):
    return text.split()

df["tokens"] = df["clean_text"].apply(tokenisasi)
print("5. Tokenisasi selesai")

# =========================
# STOPWORD REMOVAL
# =========================

stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

def stopword_removal(tokens):
    return [word for word in tokens if word not in stopwords]

df["filtered_tokens"] = df["tokens"].apply(stopword_removal)
print("6. Stopword removal selesai")

# =========================
# STATISTIK TOKEN
# =========================

print("\n=== STATISTIK TOKEN ===")
print(
    "Rata-rata token per dokumen:",
    round(df["filtered_tokens"].apply(len).mean(), 2)
)

print(
    "Jumlah token terbanyak:",
    df["filtered_tokens"].apply(len).max()
)

# =========================
# STEMMING
# =========================

print("\n7. Menyiapkan stemming...")

stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

# Ambil seluruh kata unik
unique_words = set()

for tokens in df["filtered_tokens"]:
    unique_words.update(tokens)

print(f"Jumlah kata unik: {len(unique_words)}")

# Stemming sekali per kata unik
stem_dict = {}

for i, word in enumerate(unique_words):
    stem_dict[word] = stemmer.stem(word)

    if (i + 1) % 1000 == 0:
        print(f"{i + 1} kata selesai")

print("Stemming kata unik selesai")

# Terapkan hasil stemming ke seluruh dokumen
df["stemmed_tokens"] = df["filtered_tokens"].apply(
    lambda tokens: [stem_dict[word] for word in tokens]
)

print("8. Stemming selesai")

# =========================
# FINAL TEXT
# =========================

df["final_text"] = df["stemmed_tokens"].apply(
    lambda tokens: " ".join(tokens)
)

print("9. Final text selesai")

# =========================
# DATASET FINAL
# =========================

df_clean = df[
    [
        "title",
        "label",
        "url",
        "final_text"
    ]
]

df_clean = df_clean.drop_duplicates(
    subset=["url"]
)

# =========================
# SAVE CSV
# =========================

df_clean.to_csv(
    "cleaned_news.csv",
    index=False,
    encoding="utf-8-sig"
)

print("10. CSV berhasil disimpan")

# =========================
# VALIDASI
# =========================

print("\nJumlah data:", df_clean.shape)

print("\nDistribusi Label:")
print(df_clean["label"].value_counts())

print("\nData kosong setelah preprocessing:")
print((df_clean["final_text"].str.strip() == "").sum())

print("\nPanjang rata-rata dokumen:")
print(
    round(
        df_clean["final_text"]
        .str.split()
        .apply(len)
        .mean(),
        2
    )
)

print("\nContoh hasil preprocessing:")
print(df_clean["final_text"].iloc[0][:500])