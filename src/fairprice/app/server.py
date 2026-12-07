"""Local web app: python -m fairprice.app.server  (or: python app.py)  ->  http://127.0.0.1:8000

Built on Starlette (the ASGI toolkit underneath FastAPI) + uvicorn.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ..config import LOG, load_config, setup_logging
from .predictor import Predictor

STATIC = Path(__file__).parent / "static"
MAX_PHOTOS = 12


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def create_app(smoke: bool = False) -> Starlette:
    cfg = load_config(smoke=smoke)
    pred = Predictor(cfg)

    async def index(request: Request):
        return FileResponse(STATIC / "index.html")

    async def meta(request: Request):
        m = pred.meta()
        m["smoke"] = smoke
        return JSONResponse(_clean(m))

    async def example(request: Request):
        if not pred.examples:
            return JSONResponse({"error": "No example listings yet. Run the pipeline first."}, status_code=404)
        i = int(request.query_params.get("i", 0)) % len(pred.examples)
        return JSONResponse(_clean(pred.examples[i]))

    async def photo(request: Request):
        p = pred.photo_path(request.path_params["listing_id"])
        if p is None:
            return Response(status_code=404)
        return FileResponse(p, media_type="image/jpeg")

    async def predict(request: Request):
        from PIL import Image, UnidentifiedImageError
        try:
            form = await request.form(max_files=MAX_PHOTOS, max_fields=50)
        except Exception as e:  # noqa: BLE001
            return JSONResponse({"error": f"Could not read the form: {e}"}, status_code=400)
        try:
            listing = json.loads(form.get("listing") or "{}")
        except json.JSONDecodeError:
            return JSONResponse({"error": "The listing fields were not valid JSON."}, status_code=400)
        images = []
        for up in form.getlist("photos")[:MAX_PHOTOS]:
            try:
                data = await up.read()
                images.append(Image.open(io.BytesIO(data)).convert("RGB"))
            except (UnidentifiedImageError, OSError):
                return JSONResponse({"error": f"{getattr(up, 'filename', 'A file')} is not an image we can read."},
                                    status_code=400)
        try:
            out = pred.predict(listing, images)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        except RuntimeError as e:
            return JSONResponse({"error": str(e)}, status_code=503)
        return JSONResponse(_clean(out))

    routes = [Route("/", index), Route("/api/meta", meta), Route("/api/example", example),
              Route("/api/photo/{listing_id}", photo), Route("/api/predict", predict, methods=["POST"]),
              Mount("/static", StaticFiles(directory=STATIC), name="static")]
    app = Starlette(routes=routes)
    app.state.cfg = cfg
    return app


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="serve the synthetic smoke-test model")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    setup_logging()
    app = create_app(smoke=a.smoke)
    cfg = app.state.cfg
    port = a.port or cfg["app"]["port"]
    LOG.info("Open http://%s:%d in your browser", cfg["app"]["host"], port)
    uvicorn.run(app, host=cfg["app"]["host"], port=port, log_level="warning")


if __name__ == "__main__":
    sys.exit(main())
