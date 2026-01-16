import os
import joblib
import psycopg2
from psycopg2.extras import RealDictCursor
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgres://tg_user:tg_pass@db:5432/tg_db",
)

def get_conn():
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)

BASE_DIR = os.path.dirname(__file__)
SEED_PATH = os.path.join(BASE_DIR, "seed_messages.csv")
MODEL_PATH = os.path.join(BASE_DIR, "text_model.pkl")

# 1. load seed data
seed_df = pd.read_csv(SEED_PATH)

# 2. load manual labeled data from DB
conn = get_conn()
cur = conn.cursor()
cur.execute(
    """
    SELECT text, label_manual
    FROM messages
    WHERE label_manual IS NOT NULL
    """
)
rows = cur.fetchall()
cur.close()
conn.close()

manual_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["text", "label_manual"])

if not manual_df.empty:
    manual_df = manual_df.rename(columns={"label_manual": "label"})
    all_df = pd.concat([seed_df, manual_df], ignore_index=True)
else:
    all_df = seed_df

print("Total samples for training:", len(all_df))

X = all_df["text"].tolist()
y = all_df["label"].tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ]
)

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(pipeline, MODEL_PATH)
print("Saved retrained model to", MODEL_PATH)

seed_df = pd.read_csv(SEED_PATH).dropna(subset=["text", "label"])
all_df = all_df.sample(frac=1, random_state=42).reset_index(drop=True)
