from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings
from app.storage.database import Database


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    Database(settings.database_url).initialize()
    yield


app = FastAPI(title=get_settings().app_name, version="0.1.0", lifespan=lifespan)
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {"name": get_settings().app_name, "docs": "/docs", "health": "/api/v1/health"}
