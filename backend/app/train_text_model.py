import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

texts = [
    "Terima kasih informasinya, sangat membantu",
    "Besok kita meeting jam 10 ya",
    "Saya setuju dengan pendapat Anda",
    "Website ini sangat bermanfaat",
    "Silakan cek dokumen yang saya kirim barusan",

    "Dapatkan uang jutaan rupiah tanpa kerja keras klik link ini sekarang",
    "Promo besar besaran!!! KLIK di sini untuk menang hadiah",
    "Anda terpilih memenangkan hadiah 1 Miliar, kirim data diri sekarang",
    "Kerja dari rumah gaji puluhan juta per minggu, daftar via link ini",
    "Pinjaman uang tanpa jaminan langsung cair, hubungi nomor ini",

    "Kamu bodoh banget, jangan komentar kalau ga ngerti",
    "Orang seperti kamu seharusnya diam saja",
    "Komentar kamu sampah banget",
    "Ini postingan paling tolol yang pernah saya baca",
    "Kamu benar-benar menyebalkan dan tidak berguna",
]

labels = [
    "clean",
    "clean",
    "clean",
    "clean",
    "clean",
    "spam",
    "spam",
    "spam",
    "spam",
    "spam",
    "toxic",
    "toxic",
    "toxic",
    "toxic",
    "toxic",
]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# pipeline TF-IDF + LogisticRegression
pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ]
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "text_model.pkl")
joblib.dump(pipeline, MODEL_PATH)
print("Saved text model to", MODEL_PATH)
