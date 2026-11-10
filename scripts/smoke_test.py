"""Small local smoke test for database initialization and the HTTP health route."""
from app.config import get_settings
from app.storage.database import Database


def main() -> None:
    db = Database(get_settings().database_url)
    db.initialize()
    print(db.health())


if __name__ == "__main__":
    main()
