"""
news_ingestion.py

Live news ingestion from two real sources:

  1. NewsAPI (https://newsapi.org) -- requires NEWSAPI_KEY in .env.
  2. RSS feeds via feedparser -- no key required, works out of the box.

Both paths return a normalized list of dicts:
    {source, title, description, content, url, published_at, image_url}

Nothing here is synthetic: if NEWSAPI_KEY is not set, that source is
simply skipped (with a clear log line), and if RSS feeds are unreachable
the error is surfaced rather than replaced with fake articles. Downloading
images is a separate step (download_image) so collector.py can decide what
to do with failures per-article rather than aborting the whole run.
"""

import os
import time
import logging

import requests
import feedparser

logger = logging.getLogger("news_ingestion")

NEWSAPI_URL = "https://newsapi.org/v2/top-headlines"
NEWSAPI_EVERYTHING_URL = "https://newsapi.org/v2/everything"


def fetch_from_newsapi(api_key: str, query: str = "", page_size: int = 20, country: str = None) -> list:
    """Fetch current articles from NewsAPI. Returns [] (with a log message) if no key is set."""
    if not api_key:
        logger.warning("NEWSAPI_KEY not set -- skipping NewsAPI ingestion.")
        return []

    params = {"apiKey": api_key, "pageSize": page_size}
    if query:
        url = NEWSAPI_EVERYTHING_URL
        params["q"] = query
        params["sortBy"] = "publishedAt"
    else:
        url = NEWSAPI_URL
        params["country"] = country or "us"

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        logger.error("NewsAPI request failed: %s", exc)
        return []

    if payload.get("status") != "ok":
        logger.error("NewsAPI returned an error: %s", payload.get("message"))
        return []

    articles = []
    for a in payload.get("articles", []):
        articles.append({
            "source": (a.get("source") or {}).get("name") or "unknown",
            "title": a.get("title"),
            "description": a.get("description"),
            "content": a.get("content"),
            "url": a.get("url"),
            "published_at": a.get("publishedAt"),
            "image_url": a.get("urlToImage"),
            "ingestion_method": "newsapi",
        })
    return articles


def fetch_from_rss(feed_urls: list, max_per_feed: int = 15) -> list:
    """Fetch current entries from a list of RSS feed URLs."""
    articles = []
    for feed_url in feed_urls:
        feed_url = feed_url.strip()
        if not feed_url:
            continue
        try:
            parsed = feedparser.parse(feed_url)
        except Exception as exc:
            logger.error("Failed to parse RSS feed %s: %s", feed_url, exc)
            continue

        source_name = parsed.feed.get("title", feed_url) if hasattr(parsed, "feed") else feed_url

        for entry in parsed.entries[:max_per_feed]:
            image_url = _extract_rss_image(entry)
            articles.append({
                "source": source_name,
                "title": entry.get("title"),
                "description": entry.get("summary"),
                "content": entry.get("summary"),
                "url": entry.get("link"),
                "published_at": entry.get("published", entry.get("updated")),
                "image_url": image_url,
                "ingestion_method": "rss",
            })
    return articles


def _extract_rss_image(entry) -> str:
    """RSS feeds encode the lead image inconsistently -- try the common spots."""
    if "media_content" in entry and entry.media_content:
        return entry.media_content[0].get("url")
    if "media_thumbnail" in entry and entry.media_thumbnail:
        return entry.media_thumbnail[0].get("url")
    for link in entry.get("links", []):
        if link.get("type", "").startswith("image"):
            return link.get("href")
    # Some feeds embed an <img> tag inside the summary HTML.
    summary = entry.get("summary", "")
    if "<img" in summary:
        try:
            start = summary.index('src="') + 5
            end = summary.index('"', start)
            return summary[start:end]
        except ValueError:
            pass
    return None


def download_image(image_url: str, dest_path: str, timeout: int = 15) -> bool:
    """Download image_url to dest_path. Returns True on success."""
    if not image_url:
        return False
    try:
        resp = requests.get(image_url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (research-prototype)"})
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "image" not in content_type and not image_url.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            return False
        with open(dest_path, "wb") as f:
            f.write(resp.content)
        return True
    except requests.RequestException as exc:
        logger.warning("Image download failed for %s: %s", image_url, exc)
        return False


def collect_all(newsapi_key: str = None, newsapi_query: str = "", rss_feeds: list = None) -> list:
    """Run both ingestion paths and return the combined, normalized article list."""
    articles = []
    articles.extend(fetch_from_newsapi(newsapi_key or "", query=newsapi_query))
    if rss_feeds:
        articles.extend(fetch_from_rss(rss_feeds))
    logger.info("Collected %d articles total.", len(articles))
    return articles
