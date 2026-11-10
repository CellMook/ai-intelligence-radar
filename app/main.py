from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.api.security import check_request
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


@app.middleware("http")
async def api_guard(request: Request, call_next):
    """Token + same-site guard, applied as middleware so a future endpoint cannot forget it."""
    decision = check_request(
        request.url.path,
        request.method,
        request.headers,
        str(request.base_url),
        get_settings().api_token,
    )
    if decision is not None:
        status, detail = decision
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
        return JSONResponse(status_code=status, content={"detail": detail}, headers=headers)
    return await call_next(request)


def apply_bearer_scheme(schema: dict, token_required: bool) -> dict:
    """Declare the bearer scheme in the OpenAPI schema so /docs gets an Authorize box."""
    components = schema.setdefault("components", {})
    components.setdefault("securitySchemes", {})["bearerAuth"] = {"type": "http", "scheme": "bearer"}
    if token_required:
        schema.setdefault("security", []).append({"bearerAuth": []})
    return schema


_generated_openapi = app.openapi


def _patched_openapi() -> dict:
    if app.openapi_schema:
        return app.openapi_schema
    app.openapi_schema = apply_bearer_scheme(_generated_openapi(), bool(get_settings().api_token))
    return app.openapi_schema


app.openapi = _patched_openapi  # type: ignore[method-assign]

if DASHBOARD_DIR.is_dir():
    app.mount("/", StaticFiles(directory=DASHBOARD_DIR, html=True), name="dashboard")
else:  # dashboard assets not deployed: keep the root informative

    @app.get("/")
    async def root():
        return {"name": get_settings().app_name, "docs": "/docs", "health": "/api/v1/health"}
