# backend/app/main.py
from datetime import datetime
from typing import List
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import joblib
import numpy as np
import psycopg2
from psycopg2.extras import RealDictCursor

app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# load pipeline (tfidf + model)
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "text_model.pkl")
text_pipeline = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgres://tg_user:tg_pass@db:5432/tg_db",
)

def get_conn():
    return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    predicted_label: str
    prob_clean: float
    prob_spam: float
    prob_toxic: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify-message", response_model=ClassifyResponse)
def classify_message(payload: ClassifyRequest):
    if text_pipeline is None:
        # fallback jika model belum dilatih
        predicted_label = "clean"
        prob_clean = 0.34
        prob_spam = 0.33
        prob_toxic = 0.33
    else:
        probs = text_pipeline.predict_proba([payload.text])[0]
        classes = list(text_pipeline.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}

        predicted_label = max(prob_map, key=prob_map.get)
        prob_clean = prob_map.get("clean", 0.0)
        prob_spam = prob_map.get("spam", 0.0)
        prob_toxic = prob_map.get("toxic", 0.0)

    # simpan ke DB
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO messages (
              text,
              predicted_label,
              prob_clean,
              prob_spam,
              prob_toxic
            )
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                payload.text,
                predicted_label,
                prob_clean,
                prob_spam,
                prob_toxic,
            ),
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception:
        pass

    return ClassifyResponse(
        predicted_label=predicted_label,
        prob_clean=prob_clean,
        prob_spam=prob_spam,
        prob_toxic=prob_toxic,
    )


class MessageItem(BaseModel):
    id: int
    text: str
    predicted_label: str
    prob_clean: float
    prob_spam: float
    prob_toxic: float
    created_at: datetime
    
class UpdateLabelRequest(BaseModel):
    label_manual: str


@app.get("/messages", response_model=List[MessageItem])
def get_messages(limit: int = 50):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
          id,
          text,
          predicted_label,
          prob_clean::float,
          prob_spam::float,
          prob_toxic::float,
          created_at
        FROM messages
        ORDER BY created_at DESC
        LIMIT %s
        """,
        (limit,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

@app.patch("/messages/{message_id}")
def update_message_label(message_id: int, payload: UpdateLabelRequest):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE messages
        SET label_manual = %s
        WHERE id = %s
        """,
        (payload.label_manual, message_id),
    )
    conn.commit()
    cur.close()
    conn.close()
    return {"status": "ok"}