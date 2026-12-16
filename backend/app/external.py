import json
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


PUBLIC_TOPICS = {
    "bm25": "Okapi BM25",
    "information retrieval": "Information retrieval",
    "hybrid search": "Information retrieval",
    "machine learning": "Machine learning",
    "precision and recall": "Precision and recall",
    "random forest": "Random forest",
    "term frequency": "Tf–idf",
}


class LookupUnavailable(ValueError):
    pass


def wikipedia_lookup(topic, user_agent):
    url = "https://en.wikipedia.org/w/rest.php/v1/search/page?" + urlencode({"q": topic, "limit": 5})
    request = Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            payload = json.loads(response.read(128 * 1024))
        pages = payload["pages"]
        results = []
        for page in pages:
            title = page["title"]
            if title.casefold() != topic.casefold():
                continue
            results.append({
                "title": title,
                "description": page.get("description") or "",
                "url": "https://en.wikipedia.org/wiki/" + quote(page["key"], safe=""),
                "provider": "English Wikipedia",
            })
        return results
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise LookupUnavailable from None


def external_context(term, provider):
    key = " ".join(term.casefold().split())
    topic = PUBLIC_TOPICS.get(key)
    if not topic:
        return {"status": "unsupported_topic", "sources": []}
    if provider is None:
        return {"status": "unavailable", "sources": []}
    try:
        sources = provider(topic)
    except LookupUnavailable:
        return {"status": "unavailable", "sources": []}
    if key == "hybrid search":
        sources = [
            {**source, "description": "Hybrid search can combine keyword matching with semantic "
                                      "similarity to rank results."}
            for source in sources if source["title"].casefold() == topic.casefold()
        ]
    return {"status": "found" if sources else "no_results", "sources": sources}

