"""
database.py

Single SQLite database (data/verification.db) holding everything the
system collects and computes. No table here is ever populated with
placeholder/fabricated rows -- every insert function is called from
collector.py / app.py with data that actually came from a live fetch, a
real hash computation, or a real API response.

Schema
------
articles        one row per fetched news article
images          one row per image found in an article, with all computed
                forensic/hash features
image_matches   pairwise near-duplicate / exact-duplicate links between
                images (the provenance graph)
factchecks      Google Fact Check Tools API results linked to an article
verdicts        the fused evidence-based verdict for one (article, image)
eval_labels     manually-entered ground-truth labels for the evaluation set
                (see experiments/evaluate.py) -- kept in its own table so
                research evaluation never touches the live-collection data
"""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DEFAULT_DB_PATH = os.path.join("data", "verification.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT,
    title TEXT,
    description TEXT,
    content TEXT,
    url TEXT UNIQUE,
    published_at TEXT,
    fetched_at TEXT,
    ingestion_method TEXT
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER REFERENCES articles(id),
    image_url TEXT,
    local_path TEXT,
    sha256 TEXT,
    phash TEXT,
    dhash TEXT,
    width INTEGER,
    height INTEGER,
    file_size_bytes INTEGER,
    file_format TEXT,
    exif_json TEXT,
    fft_features_json TEXT,
    jpeg_forensics_json TEXT,
    fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS image_matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER REFERENCES images(id),
    matched_image_id INTEGER REFERENCES images(id),
    match_type TEXT,        -- 'exact_sha256' | 'near_duplicate_phash'
    hash_distance INTEGER,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS factchecks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER REFERENCES articles(id),
    query TEXT,
    claim_text TEXT,
    claimant TEXT,
    rating TEXT,
    publisher TEXT,
    review_url TEXT,
    review_date TEXT,
    fetched_at TEXT
);

CREATE TABLE IF NOT EXISTS verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER REFERENCES articles(id),
    image_id INTEGER REFERENCES images(id),
    verdict TEXT,
    score REAL,
    explanation_json TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS eval_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path TEXT UNIQUE,
    true_label TEXT,        -- 'real' | 'ai_generated'
    notes TEXT
);
"""


def get_db_path():
    return os.environ.get("VERIFICATION_DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_conn(db_path=None):
    db_path = db_path or get_db_path()
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=None):
    with get_conn(db_path) as conn:
        conn.executescript(SCHEMA)


def now():
    return datetime.utcnow().isoformat()


# --------------------------------------------------------------------------
# Articles
# --------------------------------------------------------------------------

def insert_article(conn, source, title, description, content, url, published_at, ingestion_method):
    """Insert an article, or return the existing row id if this URL was already collected."""
    cur = conn.execute("SELECT id FROM articles WHERE url = ?", (url,))
    row = cur.fetchone()
    if row:
        return row["id"], False
    cur = conn.execute(
        """INSERT INTO articles (source, title, description, content, url, published_at,
                                  fetched_at, ingestion_method)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (source, title, description, content, url, published_at, now(), ingestion_method),
    )
    return cur.lastrowid, True


def get_article(conn, article_id):
    return conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,)).fetchone()


def list_articles(conn, limit=200):
    return conn.execute(
        "SELECT * FROM articles ORDER BY fetched_at DESC LIMIT ?", (limit,)
    ).fetchall()


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------

def insert_image(conn, article_id, image_url, local_path, sha256, phash, dhash,
                  width, height, file_size_bytes, file_format,
                  exif_dict, fft_features, jpeg_forensics):
    cur = conn.execute(
        """INSERT INTO images (article_id, image_url, local_path, sha256, phash, dhash,
                                width, height, file_size_bytes, file_format,
                                exif_json, fft_features_json, jpeg_forensics_json, fetched_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (article_id, image_url, local_path, sha256, phash, dhash, width, height,
         file_size_bytes, file_format, json.dumps(exif_dict), json.dumps(fft_features),
         json.dumps(jpeg_forensics), now()),
    )
    return cur.lastrowid


def get_image(conn, image_id):
    return conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()


def list_images_for_article(conn, article_id):
    return conn.execute("SELECT * FROM images WHERE article_id = ?", (article_id,)).fetchall()


def list_all_images(conn, exclude_id=None):
    if exclude_id is None:
        return conn.execute("SELECT * FROM images").fetchall()
    return conn.execute("SELECT * FROM images WHERE id != ?", (exclude_id,)).fetchall()


# --------------------------------------------------------------------------
# Image matches (provenance)
# --------------------------------------------------------------------------

def insert_image_match(conn, image_id, matched_image_id, match_type, hash_distance):
    conn.execute(
        """INSERT INTO image_matches (image_id, matched_image_id, match_type, hash_distance, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (image_id, matched_image_id, match_type, hash_distance, now()),
    )


def get_matches_for_image(conn, image_id):
    return conn.execute(
        """SELECT m.*, i.article_id AS matched_article_id, a.title AS matched_title,
                  a.source AS matched_source, a.published_at AS matched_published_at,
                  a.url AS matched_url
           FROM image_matches m
           JOIN images i ON i.id = m.matched_image_id
           JOIN articles a ON a.id = i.article_id
           WHERE m.image_id = ?
           ORDER BY m.hash_distance ASC""",
        (image_id,),
    ).fetchall()


# --------------------------------------------------------------------------
# Fact checks
# --------------------------------------------------------------------------

def insert_factcheck(conn, article_id, query, claim_text, claimant, rating, publisher,
                      review_url, review_date):
    conn.execute(
        """INSERT INTO factchecks (article_id, query, claim_text, claimant, rating, publisher,
                                    review_url, review_date, fetched_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (article_id, query, claim_text, claimant, rating, publisher, review_url, review_date, now()),
    )


def get_factchecks_for_article(conn, article_id):
    return conn.execute("SELECT * FROM factchecks WHERE article_id = ?", (article_id,)).fetchall()


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------

def insert_verdict(conn, article_id, image_id, verdict, score, explanation):
    conn.execute(
        """INSERT INTO verdicts (article_id, image_id, verdict, score, explanation_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (article_id, image_id, verdict, score, json.dumps(explanation), now()),
    )


def get_verdict_for_image(conn, image_id):
    return conn.execute(
        "SELECT * FROM verdicts WHERE image_id = ? ORDER BY created_at DESC LIMIT 1", (image_id,)
    ).fetchone()


# --------------------------------------------------------------------------
# Dashboard stats (all computed live from the tables above -- nothing here
# is a hardcoded number)
# --------------------------------------------------------------------------

def get_stats(conn):
    n_articles = conn.execute("SELECT COUNT(*) c FROM articles").fetchone()["c"]
    n_images = conn.execute("SELECT COUNT(*) c FROM images").fetchone()["c"]
    n_matches = conn.execute("SELECT COUNT(*) c FROM image_matches").fetchone()["c"]
    n_factchecks = conn.execute("SELECT COUNT(*) c FROM factchecks").fetchone()["c"]
    verdict_counts = conn.execute(
        "SELECT verdict, COUNT(*) c FROM verdicts GROUP BY verdict"
    ).fetchall()
    return {
        "n_articles": n_articles,
        "n_images": n_images,
        "n_image_matches": n_matches,
        "n_factchecks": n_factchecks,
        "verdict_counts": {r["verdict"]: r["c"] for r in verdict_counts},
    }
