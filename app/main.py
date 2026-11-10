from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import get_settings
from app.storage.database import Database

# The dashboard is plain static files (vendored Vue, no build step) so a local
# deployment needs nothing but this process.
DASHBOARD_DIR = get_settings().dashboard_path


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    Database(settings.database_url).initialize()
    yield


app = FastAPI(title=get_settings().app_name, version="0.1.0", lifespan=lifespan)
app.include_router(router, prefix="/api/v1")

if DASHBOARD_DIR.is_dir():
    app.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
else:  # dashboard assets not deployed: keep the root informative

    @app.get("/")
    async def root():
        return {"name": get_settings().app_name, "docs": "/docs", "health": "/api/v1/health"}
