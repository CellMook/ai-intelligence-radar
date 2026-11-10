import argparse
import asyncio
from datetime import datetime, timezone
from uuid import uuid4

import uvicorn

from app.config import get_settings
from app.graph.workflow import radar_graph
from app.storage.database import Database


async def run_once() -> None:
    settings = get_settings()
    Database(settings.database_url).initialize()
    run_id = uuid4().hex[:16]
    started_at = datetime.now(timezone.utc).isoformat()
    result = await radar_graph.ainvoke(
        {"run_id": run_id, "started_at": started_at, "articles": [], "events": [], "errors": [], "stats": {}}
    )
    print(f"Run: {run_id}")
    print(f"Stats: {result.get('stats', {})}")
    if result.get("errors"):
        print(f"Warnings/errors: {len(result['errors'])}")
        for error in result["errors"][:10]:
            print(f" - {error}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="airadar")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("run", help="Run one intelligence collection and analysis cycle")
    serve = subparsers.add_parser("serve", help="Start the HTTP API")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "run":
        asyncio.run(run_once())
    elif args.command == "serve":
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
