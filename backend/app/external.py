import json
from html import unescape
from pathlib import Path
import re
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen


PUBLIC_TOPICS = {
    "bm25": "Okapi BM25",
    "information retrieval": "Information retrieval",
    "hybrid search": "Information retrieval",
    "machine learning": "Machine learning",
    "precision and recall": "Precision and recall",
    "random forest": "Random forest",
    "term frequency": "Tf–idf",
    "photosynthesis": "Photosynthesis",
    "gravity": "Gravity",
    "greenhouse effect": "Greenhouse effect",
    "rayleigh scattering": "Rayleigh scattering",
    "why is the sky blue": "Rayleigh scattering",
    "capital of france": "Paris",
}
PUBLIC_ASK = re.compile(r"^(?:what (?:is|are) (?:the )?|(?:define|explain|tell me about) )(.+)$", re.I)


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
                "excerpt": " ".join(unescape(re.sub(r"<[^>]*>", "", page.get("excerpt") or "")).split())[:360],
                "url": "https://en.wikipedia.org/wiki/" + quote(page["key"], safe=""),
                "provider": "English Wikipedia",
            })
        return results
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise LookupUnavailable from None


def configured_topics(path=None):
    topics = PUBLIC_TOPICS.copy()
    if not path:
        return topics
    additions = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(additions, dict) or any(not isinstance(title, str) or not alias.strip() or
            not title.strip() or len(alias) > 160 or len(title) > 160 or not title.isprintable()
            for alias, title in additions.items())):
        raise ValueError("Public topics must be a JSON object mapping public aliases to Wikipedia article titles.")
    topics.update((" ".join(alias.casefold().split()), title.strip()) for alias, title in additions.items())
    return topics


def public_topic_request(query, term=None):
    if term:
        return term
    query = query.rstrip("?.!")
    match = PUBLIC_ASK.fullmatch(query)
    return (match[1] if match else query).strip(" \"'“”‘’")


def external_context(term, provider, topics=None):
    key = " ".join(term.casefold().split())
    topic = (PUBLIC_TOPICS if topics is None else topics).get(key)
    if not topic:
        return {"status": "unsupported_topic", "sources": []}
    if provider is None:
        return {"status": "unavailable", "sources": []}
    try:
        sources = provider(topic)
    except LookupUnavailable:
        return {"status": "unavailable", "sources": []}
    sources = [source for source in sources if (url := urlsplit(source["url"])).scheme == "https"
               and url.netloc == "en.wikipedia.org" and url.path.startswith("/wiki/")]
    if key == "hybrid search" and topic == PUBLIC_TOPICS[key]:
        sources = [
            {**source, "description": "Hybrid search can combine keyword matching with semantic "
                                      "similarity to rank results."}
            for source in sources if source["title"].casefold() == topic.casefold()
        ]
    return {"status": "found" if sources else "no_results", "sources": sources}

