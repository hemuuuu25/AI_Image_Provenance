"""
factcheck.py

Fact-check retrieval for the news-image verification system.

Primary source:
    Google Fact Check Tools Claim Search API, when an API key is configured.

Free fallback:
    Google News RSS searches targeted at known fact-checking publishers.
    This fallback does NOT claim that every returned article is a verified
    fact-check. It simply retrieves potentially relevant fact-check articles.

Important:
    - A fact-check about a topic is not automatically a fact-check about
      the specific image.
    - No fact-check found is NOT evidence that an image/article is true.
    - The fallback does not invent truth ratings.
    - Missing ratings are returned as None.
"""

import logging
import re
import html
import urllib.parse
import xml.etree.ElementTree as ET

import requests

logger = logging.getLogger("factcheck")

# ---------------------------------------------------------------------
# Google Fact Check API
# ---------------------------------------------------------------------

FACTCHECK_URL = (
    "https://factchecktools.googleapis.com/v1alpha1/claims:search"
)

# ---------------------------------------------------------------------
# Free fallback
# ---------------------------------------------------------------------

GOOGLE_NEWS_RSS = (
    "https://news.google.com/rss/search?"
    "q={query}&hl=en-US&gl=US&ceid=US:en"
)

# Publicly searchable fact-check publishers.
# We search them individually so ordinary news articles are less likely
# to dominate the results.
FACTCHECK_SOURCES = {
    "Snopes": "snopes.com",
    "PolitiFact": "politifact.com",
    "Reuters Fact Check": "reuters.com",
    "AP Fact Check": "apnews.com",
    "AFP Fact Check": "factcheck.afp.com",
}


# ---------------------------------------------------------------------
# Google API
# ---------------------------------------------------------------------

def search_google_claims(
    api_key: str,
    query: str,
    language_code: str = "en",
    page_size: int = 10,
) -> list:
    """
    Search Google's Fact Check Tools API.

    Returns:
        A list of fact-check dictionaries.

    Returns [] if:
        - API key is missing
        - query is empty
        - request fails
    """

    if not api_key:
        return []

    if not query or not query.strip():
        return []

    params = {
        "key": api_key,
        "query": query,
        "languageCode": language_code,
        "pageSize": page_size,
    }

    try:
        response = requests.get(
            FACTCHECK_URL,
            params=params,
            timeout=15,
        )

        response.raise_for_status()
        payload = response.json()

    except requests.RequestException as exc:
        logger.error(
            "Google Fact Check API request failed: %s",
            exc,
        )
        return []

    except ValueError as exc:
        logger.error(
            "Google Fact Check API returned invalid JSON: %s",
            exc,
        )
        return []

    results = []

    for claim in payload.get("claims", []):
        claim_text = claim.get("text")
        claimant = claim.get("claimant")

        for review in claim.get("claimReview", []):

            publisher = review.get("publisher") or {}

            results.append({
                "query": query,
                "claim_text": claim_text,
                "claimant": claimant,
                "rating": review.get("textualRating"),
                "publisher": publisher.get("name"),
                "review_url": review.get("url"),
                "review_date": review.get("reviewDate"),
            })

    return results


# ---------------------------------------------------------------------
# Free RSS fallback
# ---------------------------------------------------------------------

def _clean_text(value: str) -> str:
    """Remove HTML and normalize whitespace."""

    if not value:
        return ""

    value = html.unescape(value)

    value = re.sub(
        r"<[^>]+>",
        " ",
        value,
    )

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip()


def _search_source(
    query: str,
    source_name: str,
    domain: str,
    max_results: int = 5,
) -> list:
    """
    Search Google News RSS for articles from one known source.

    This does not assign a truth rating. The returned article is simply
    surfaced as potentially relevant evidence.
    """

    search_query = f'"{query}" site:{domain}'

    encoded_query = urllib.parse.quote_plus(search_query)

    url = GOOGLE_NEWS_RSS.format(
        query=encoded_query
    )

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 "
                    "(Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 "
                    "Chrome/120 Safari/537.36"
                )
            },
            timeout=15,
        )

        response.raise_for_status()

    except requests.RequestException as exc:
        logger.warning(
            "Free fact-check search failed for %s: %s",
            source_name,
            exc,
        )
        return []

    try:
        root = ET.fromstring(response.content)

    except ET.ParseError as exc:
        logger.warning(
            "Could not parse RSS response from %s: %s",
            source_name,
            exc,
        )
        return []

    results = []

    for item in root.findall(".//item")[:max_results]:

        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        description = item.findtext("description") or ""
        pub_date = item.findtext("pubDate") or ""

        title = _clean_text(title)
        description = _clean_text(description)

        if not link:
            continue

        # Google News sometimes returns an intermediary link.
        # We keep the URL exactly as returned rather than fabricating
        # a destination URL.
        results.append({
            "query": query,
            "claim_text": title,
            "claimant": None,

            # IMPORTANT:
            # We do not infer True/False from an article title.
            "rating": None,

            "publisher": source_name,
            "review_url": link,
            "review_date": pub_date,
        })

    return results


def search_free_factchecks(
    query: str,
    max_results_per_source: int = 3,
) -> list:
    """
    Free fact-check fallback.

    Searches several publicly accessible fact-check publishers through
    Google News RSS.

    No API key is required.
    """

    if not query or not query.strip():
        return []

    all_results = []

    for source_name, domain in FACTCHECK_SOURCES.items():

        source_results = _search_source(
            query=query,
            source_name=source_name,
            domain=domain,
            max_results=max_results_per_source,
        )

        all_results.extend(source_results)

    # Remove duplicate URLs.
    unique_results = []
    seen_urls = set()

    for result in all_results:

        url = result.get("review_url")

        if not url:
            continue

        if url in seen_urls:
            continue

        seen_urls.add(url)
        unique_results.append(result)

    logger.info(
        "Free fact-check fallback found %d possible results.",
        len(unique_results),
    )

    return unique_results


# ---------------------------------------------------------------------
# Main function used by app.py
# ---------------------------------------------------------------------

def search_claims(
    api_key: str,
    query: str,
    language_code: str = "en",
    page_size: int = 10,
) -> list:
    """
    Main fact-check search function.

    Behavior:

        1. If Google API key exists:
               Search Google Fact Check API.

        2. If the API key is missing OR Google returns no results:
               Use the free RSS fallback.

    The function preserves the original interface expected by app.py.
    """

    if not query or not query.strip():
        return []

    # ---------------------------------------------------------------
    # 1. Google Fact Check API
    # ---------------------------------------------------------------

    if api_key:

        logger.info(
            "Searching Google Fact Check Tools API..."
        )

        google_results = search_google_claims(
            api_key=api_key,
            query=query,
            language_code=language_code,
            page_size=page_size,
        )

        if google_results:

            logger.info(
                "Google Fact Check API returned %d results.",
                len(google_results),
            )

            return google_results

        logger.warning(
            "Google Fact Check API returned no results. "
            "Trying free fallback."
        )

    else:

        logger.info(
            "GOOGLE_FACTCHECK_API_KEY not set. "
            "Using free fact-check fallback."
        )

    # ---------------------------------------------------------------
    # 2. Free fallback
    # ---------------------------------------------------------------

    return search_free_factchecks(
        query=query,
        max_results_per_source=3,
    )


# ---------------------------------------------------------------------
# Query construction
# ---------------------------------------------------------------------

def build_query_from_article(
    title: str,
    description: str = "",
) -> str:
    """
    Build a short keyword-style query.

    The Google API and RSS search work better with a concise query
    than with an entire article body.
    """

    text = (title or "").strip()

    if not text:
        text = (description or "").strip()

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    # Avoid extremely long queries.
    if len(text) > 120:
        text = text[:120]

    return text