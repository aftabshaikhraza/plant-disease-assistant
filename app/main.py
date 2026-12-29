from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import router

app = FastAPI(title="Plant Disease Diagnostic Assistant")
app.include_router(router)

# Folder next to this file: app/static/
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the upload page at the site's main address."""
    return FileResponse(
        STATIC_DIR / "index.html",
        # Browsers may keep a copy, but must check with the server before
        # reusing it -- so visitors always get the latest page after a deploy.
        headers={"Cache-Control": "no-cache"},
    )