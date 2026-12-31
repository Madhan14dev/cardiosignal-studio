import mimetypes
from pathlib import Path

from starlette.applications import Starlette
from starlette.responses import FileResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from app.main import app as api

FRONTEND = Path(__file__).resolve().parents[1] / "frontend" / "dist"
mimetypes.add_type("image/webp", ".webp")
public_files = StaticFiles(directory=FRONTEND)


async def frontend_page(request):
    return FileResponse(FRONTEND / "index.html")


app = Starlette(routes=[
    *[Route(path, frontend_page) for path in ("/", "/ecg", "/pcg")],
    Mount("/assets", app=StaticFiles(directory=FRONTEND / "assets")),
    *[
        Route(f"/{path.name}", public_files, methods=["GET"])
        for path in FRONTEND.iterdir()
        if path.is_file() and path.name != "index.html"
    ],
    Mount("/", app=api),
])
