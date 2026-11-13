from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.api.security import authenticate, check_request
from app.config import get_settings
from app.storage.database import Database
from app.users import load_api_users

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


class DashboardStatic(StaticFiles):
    """Dashboard assets always revalidate (cheap: the ETag turns re-requests into 304s).

    Without an explicit Cache-Control the browser falls back to heuristic caching
    and can serve an old app.js beside a freshly fetched index.html after an
    update. That version mix blanks the page — the new template calls helpers an
    old script never defined — so every asset must be validated as a set.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["cache-control"] = "no-cache"
        return response


@app.middleware("http")
async def api_guard(request: Request, call_next):
    """Token/role + same-site guard, applied as middleware so a future endpoint cannot forget it."""
    settings = get_settings()
    # A malformed users.yaml raises: answering "open" would silently grant everything,
    # so let the request fail (500) until the operator fixes the file.
    users = load_api_users()
    decision = check_request(
        request.url.path,
        request.method,
        request.headers,
        str(request.base_url),
        settings.api_token,
        users,
    )
    if decision is not None:
        status, detail = decision
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
        return JSONResponse(status_code=status, content={"detail": detail}, headers=headers)
    if request.url.path.startswith("/api/"):
        # check_request above already rejected unknown tokens when any are configured,
        # so authenticate() cannot return None here; open mode is anonymous admin.
        principal = authenticate(request.headers, settings.api_token, users)
        request.state.principal = principal or ("anonymous", "admin")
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
    app.mount("/", DashboardStatic(directory=DASHBOARD_DIR, html=True), name="dashboard")
else:  # dashboard assets not deployed: keep the root informative

    @app.get("/")
    async def root():
        return {"name": get_settings().app_name, "docs": "/docs", "health": "/api/v1/health"}
