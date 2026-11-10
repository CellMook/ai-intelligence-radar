from abc import ABC, abstractmethod

from app.models import Article


class BaseSource(ABC):
    source_id: str
    source_name: str
    # Recorded in the source_health table; each concrete class overrides it.
    source_type: str = "other"

    @abstractmethod
    async def fetch(self) -> list[Article]:
        """Fetch recent articles from this source."""
