from abc import ABC, abstractmethod

from app.models import Article


class BaseSource(ABC):
    source_id: str
    source_name: str

    @abstractmethod
    async def fetch(self) -> list[Article]:
        """Fetch recent articles from this source."""
