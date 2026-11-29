import html
from xml.etree import ElementTree

import httpx

NEWS_RSS = "https://news.google.com/rss/search"


def web_search(query: str, max_results: int = 5) -> str:
    """Search Google News from this process. OpenRouter is not involved."""
    text = " ".join((query or "").split())[:200]
    if not text:
        return "Empty search query."
    try:
        response = httpx.get(
            NEWS_RSS,
            params={"q": text, "hl": "en-US", "gl": "US", "ceid": "US:en"},
            headers={"User-Agent": "ANA-Fantasy-Search"},
            timeout=15.0,
            follow_redirects=True,
        )
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
    except Exception as exc:
        return f"Web search failed: {exc}"

    lines = []
    for item in root.findall(".//item")[:max_results]:
        title = html.unescape((item.findtext("title") or "Untitled").strip())
        url = (item.findtext("link") or "").strip()
        source = html.unescape((item.findtext("source") or "").strip())
        published = (item.findtext("pubDate") or "").strip()
        lines.append(f"{len(lines) + 1}. {title}\n{source} | {published}\n{url}")
    if not lines:
        return "No web results."
    return "\n\n".join(lines)
