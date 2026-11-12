import hashlib
import re
from datetime import UTC, datetime
from xml.etree import ElementTree

from app.models import Article
from app.sources.base import BaseSource
from app.sources.client import source_client

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
CATEGORY_RE = re.compile(r"^[a-z]{2,6}(\.[A-Za-z][A-Za-z0-9\-]{1,9})?$")  # cs.AI, stat.ML, math.OC, q-bio...
ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def parse_arxiv_feed(text: str, category: str) -> list[Article]:
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"arXiv returned unparsable XML: {exc}") from exc
    articles: list[Article] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = _clean_text(entry.findtext(f"{ATOM}id"))
        arxiv_id = re.sub(r"^https?://arxiv.org/abs/", "", raw_id)
        if not arxiv_id:
            continue
        title = _clean_text(entry.findtext(f"{ATOM}title"))
        summary = _clean_text(entry.findtext(f"{ATOM}summary"))
        if not title:
            continue
        link = entry.find(f"{ATOM}link")
        url = link.get("href") if link is not None else f"https://arxiv.org/abs/{arxiv_id}"
        primary = entry.find(f"{ARXIV_NS}primary_category")
        primary_term = primary.get("term") if primary is not None else category
        authors = [_clean_text(a.findtext(f"{ATOM}name")) for a in entry.findall(f"{ATOM}author")]
        authors = [a for a in authors if a]
        published_at = None
        published_raw = entry.findtext(f"{ATOM}published") or entry.findtext(f"{ATOM}updated")
        if published_raw:
            try:
                published_at = datetime.fromisoformat(_clean_text(published_raw))
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=UTC)
            except ValueError:
                published_at = None
        articles.append(
            Article(
                id=hashlib.sha256(f"arxiv:{arxiv_id}".encode()).hexdigest()[:20],
                title=title,
                url=url,
                source_id=f"arxiv:{category}",
                source_name=f"arXiv · {category}",
                publisher_domain="arxiv.org",
                content=summary[:12000],
                author=", ".join(authors[:5]) or None,
                published_at=published_at,
                category="research",
                metadata={
                    "arxiv_id": arxiv_id,
                    "primary_category": primary_term,
                    "authors": authors,
                },
            )
        )
    return articles


class ArxivSource(BaseSource):
    """Fetches recent papers for one arXiv category via the official Atom API."""

    API_URL = "https://export.arxiv.org/api/query"
    source_type = "arxiv"

    def __init__(self, category: str, max_results: int = 20, timeout: float = 25.0) -> None:
        if not CATEGORY_RE.match(category):
            raise ValueError(f"invalid arXiv category: {category!r}")
        self.category = category
        self.max_results = max(1, min(100, max_results))
        self.timeout = timeout
        self.source_id = f"arxiv:{category}"
        self.source_name = f"arXiv · {category}"

    async def fetch(self) -> list[Article]:
        params = {
            "search_query": f"cat:{self.category}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": 0,
            "max_results": self.max_results,
        }
        async with source_client(timeout=self.timeout, follow_redirects=True) as client:
            response = await client.get(self.API_URL, params=params, headers={"User-Agent": "AI-Intelligence-Radar/0.1"})
            response.raise_for_status()
        return parse_arxiv_feed(response.text, self.category)
