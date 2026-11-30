"""
collector.py

Run this to do one full live-collection pass:
    1. Fetch current articles (NewsAPI + RSS).
    2. Download each article's lead image.
    3. Compute every image-analysis feature (hashes, EXIF, FFT, JPEG).
    4. Run provenance matching against everything already collected.
    5. Query the Google Fact Check Tools API for the article's topic.
    6. Fuse all of it into a verdict and store everything in SQLite.

Usage:
    python collector.py                  # one pass
    python collector.py --loop 1800      # repeat every 1800 seconds

Nothing in this script invents data: every DB row corresponds to a real
HTTP response or a real computation on a real downloaded file. If a
source is unreachable or unconfigured, that step is skipped and logged,
not backfilled with placeholders.
"""

import argparse
import logging
import os
import time
import uuid

from dotenv import load_dotenv

import database as db
import news_ingestion, image_analysis, provenance, factcheck, evidence_fusion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("collector")


def run_once(data_dir: str):
    images_dir = os.path.join(data_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    newsapi_key = os.environ.get("NEWSAPI_KEY", "")
    newsapi_query = os.environ.get("NEWSAPI_QUERY", "")
    rss_feeds = [f for f in os.environ.get("RSS_FEEDS", "").split(",") if f.strip()]
    factcheck_key = os.environ.get("GOOGLE_FACTCHECK_API_KEY", "")

    articles = news_ingestion.collect_all(newsapi_key, newsapi_query, rss_feeds)
    if not articles:
        logger.warning("No articles collected this pass (check NEWSAPI_KEY / RSS_FEEDS in .env).")
        return

    with db.get_conn() as conn:
        for art in articles:
            if not art.get("url"):
                continue

            article_id, is_new = db.insert_article(
                conn, art["source"], art["title"], art["description"], art["content"],
                art["url"], art["published_at"], art["ingestion_method"],
            )
            if not is_new:
                continue  # already collected this article in a previous pass

            logger.info("New article [%s]: %s", art["source"], art["title"])

            # -- fact-check lookup (real API call, or skipped if no key) --
            query = factcheck.build_query_from_article(art["title"], art["description"])
            for fc in factcheck.search_claims(factcheck_key, query):
                db.insert_factcheck(conn, article_id, fc["query"], fc["claim_text"], fc["claimant"],
                                     fc["rating"], fc["publisher"], fc["review_url"], fc["review_date"])

            # -- image download + analysis --
            image_url = art.get("image_url")
            if not image_url:
                continue

            ext = os.path.splitext(image_url.split("?")[0])[1] or ".jpg"
            if len(ext) > 5:
                ext = ".jpg"
            local_path = os.path.join(images_dir, f"{uuid.uuid4().hex}{ext}")

            if not news_ingestion.download_image(image_url, local_path):
                continue

            try:
                features = image_analysis.analyze_image_file(local_path)
            except Exception as exc:
                logger.warning("Image analysis failed for %s: %s", local_path, exc)
                continue

            image_id = db.insert_image(
                conn, article_id, image_url, local_path,
                features["sha256"], features["phash"], features["dhash"],
                features["width"], features["height"], features["file_size_bytes"], features["format"],
                features["exif"], features["fft_features"], features["jpeg_forensics"],
            )
            image_row = db.get_image(conn, image_id)

            matches = provenance.find_and_record_matches(conn, image_row)
            if matches:
                logger.info("  -> %d prior appearance(s) found for this image.", len(matches))

            article_row = db.get_article(conn, article_id)
            verdict, score, explanation = evidence_fusion.compute_verdict(conn, article_row, image_row)
            db.insert_verdict(conn, article_id, image_id, verdict, score, explanation)
            logger.info("  -> verdict: %s (score=%.1f)", verdict, score)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Collect live news + images and run verification analysis.")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    parser.add_argument("--loop", type=int, default=0, help="Re-run every N seconds instead of once.")
    args = parser.parse_args()

    db.init_db(os.path.join(args.data_dir, "verification.db"))
    os.environ["VERIFICATION_DB_PATH"] = os.path.join(args.data_dir, "verification.db")

    run_once(args.data_dir)
    while args.loop > 0:
        logger.info("Sleeping %d seconds before next collection pass...", args.loop)
        time.sleep(args.loop)
        run_once(args.data_dir)


if __name__ == "__main__":
    main()
