import re
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

BASE_URL = "https://cctv.jogjaprov.go.id"
API_URL = f"{BASE_URL}/api/v1"
STREAM_ROOT = "/cctv-proxy/"
CAMERA_ROUTES = {
    "simpang-monjali-view-selatan": ("Utara", "Selatan"),
    "pos-polisi-janti-arah-barat": ("Timur", "Barat"),
    "simpang-gamping-arah-timur": ("Barat", "Timur"),
    "simpang-wojo": ("Selatan", "Utara"),
    "simpang-dongkelan": ("Barat daya", "Timur laut"),
    "simpang-giwangan": ("Tenggara", "Barat laut"),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(20, read=30), follow_redirects=False)
    app.state.details = {}
    yield
    await app.state.client.aclose()


app = FastAPI(
    title="Jogja CCTV Restream API",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
)
WEB_ROOT = Path(__file__).resolve().parent.parent / "frontend" / "dist"


async def get_json(url: str, **kwargs):
    try:
        response = await app.state.client.get(url, **kwargs)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(502, "Gagal mengambil data dari server CCTV") from exc


def map_camera(item: dict, categories: Optional[dict[str, str]] = None) -> dict:
    attrs = item.get("attributes", {})
    rel = item.get("relationships", {}).get("categories", {}).get("data", [])
    return {
        "id": item.get("id"),
        "slug": attrs.get("slug"),
        "name": attrs.get("alias_name") or attrs.get("name") or "Kamera CCTV",
        "group": attrs.get("group_name") or "Tidak diketahui",
        "connected": bool(attrs.get("connected")),
        "featured": bool(attrs.get("featured")),
        "lat": attrs.get("lat"),
        "lng": attrs.get("lng"),
        "categories": [categories.get(str(c.get("id")), "") for c in rel if categories and categories.get(str(c.get("id")))],
    }


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/cameras")
async def cameras():
    data = await get_json(f"{API_URL}/location-pins", params={
        "include": "categories",
        "filter[has_coords]": "true",
        "filter[has_slug]": "true",
        "filter[event_active]": "true",
        "filter[disabled]": "false",
        "fields[location-pins]": "slug,name,alias_name,group_name,lat,lng,featured,connected,categories",
        "fields[categories]": "name",
    })
    categories = {str(item["id"]): item.get("attributes", {}).get("name", "") for item in data.get("included", []) if item.get("type") == "categories"}
    by_slug = {item.get("attributes", {}).get("slug"): item for item in data.get("data", [])}
    selected = []
    for slug, (approach, travel) in CAMERA_ROUTES.items():
        item = by_slug.get(slug)
        if not item:
            continue
        selected.append({**map_camera(item, categories), "approach": approach, "entry_direction": f"{travel} → pusat kota"})
    return {"cameras": selected}


async def camera_detail(slug: str) -> dict:
    cached = app.state.details.get(slug)
    if cached and cached[0] > monotonic():
        return cached[1]
    data = await get_json(f"{API_URL}/location-pins", params={
        "include": "area,categories",
        "filter[slug]": slug,
        "fields[location-pins]": "name,alias_name,description,group_name,stream_url,lat,lng,categories,connected",
    })
    items = data.get("data", [])
    if not items:
        raise HTTPException(404, "Kamera tidak ditemukan")
    item = items[0]
    attrs = item.get("attributes", {})
    stream_url = attrs.get("stream_url", "")
    parsed = urlsplit(stream_url)
    if parsed.scheme != "https" or parsed.hostname != "cctv.jogjaprov.go.id" or not parsed.path.startswith(STREAM_ROOT):
        raise HTTPException(502, "URL stream kamera tidak valid")
    detail = {**map_camera(item), "description": attrs.get("description"), "stream_url": stream_url}
    app.state.details[slug] = (monotonic() + 60, detail)
    return detail


@app.get("/api/cameras/{slug}")
async def camera(slug: str):
    return await camera_detail(slug)


def proxy_target(stream_url: str, resource: str) -> str:
    if not resource or any(part in ("", ".", "..") for part in resource.split("/")):
        raise HTTPException(400, "Resource stream tidak valid")
    if resource == "index.m3u8":
        return stream_url
    base = urlsplit(stream_url)
    target = urlsplit(urljoin(stream_url, quote(resource, safe="/._-")))
    if target.scheme != "https" or target.hostname != base.hostname or not target.path.startswith(base.path.rsplit("/", 1)[0] + "/"):
        raise HTTPException(400, "Resource stream tidak valid")
    return target.geturl()


def rewrite_playlist(text: str, slug: str, playlist_url: str) -> str:
    prefix = f"/api/streams/{quote(slug, safe='')}/"

    def local_url(uri: str) -> str:
        target = urlsplit(urljoin(playlist_url, uri))
        source = urlsplit(playlist_url)
        if target.hostname != source.hostname or not target.path.startswith(source.path.rsplit("/", 1)[0] + "/"):
            raise HTTPException(502, "Playlist berisi resource di luar direktori stream")
        relative = target.path[len(source.path.rsplit("/", 1)[0]) + 1:]
        return prefix + quote(relative, safe="/._-") + (("?" + target.query) if target.query else "")

    text = re.sub(r'URI="([^"]+)"', lambda m: f'URI="{local_url(m.group(1))}"', text)
    return "\n".join(local_url(line.strip()) if line.strip() and not line.lstrip().startswith("#") else line for line in text.splitlines())


@app.get("/api/streams/{slug}/{resource:path}")
async def stream(slug: str, resource: str):
    detail = await camera_detail(slug)
    target = proxy_target(detail["stream_url"], resource)
    client: httpx.AsyncClient = app.state.client
    try:
        upstream = await client.send(client.build_request("GET", target), stream=True)
        upstream.raise_for_status()
    except httpx.HTTPStatusError as exc:
        await exc.response.aclose()
        raise HTTPException(exc.response.status_code, "Sumber stream menolak permintaan") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Sumber stream tidak dapat dihubungi") from exc

    content_type = upstream.headers.get("content-type", "application/octet-stream")
    if resource.endswith(".m3u8") or "mpegurl" in content_type:
        body = await upstream.aread()
        await upstream.aclose()
        try:
            playlist = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(502, "Playlist tidak valid") from exc
        return Response(rewrite_playlist(playlist, slug, target), media_type="application/vnd.apple.mpegurl", headers={"Cache-Control": "no-store"})

    async def content():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    headers = {key: upstream.headers[key] for key in ("content-length", "accept-ranges") if key in upstream.headers}
    return StreamingResponse(content(), media_type=content_type, headers=headers)


if (WEB_ROOT / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_ROOT / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
async def frontend(path: str):
    if path == "api" or path.startswith("api/"):
        raise HTTPException(404, "Endpoint tidak ditemukan")
    if not (WEB_ROOT / "index.html").is_file():
        raise HTTPException(503, "Frontend belum dibangun. Jalankan python run.py dari root project.")
    requested = (WEB_ROOT / path).resolve()
    if requested.is_relative_to(WEB_ROOT) and requested.is_file():
        return FileResponse(requested)
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/", include_in_schema=False)
async def frontend_root():
    if not (WEB_ROOT / "index.html").is_file():
        raise HTTPException(503, "Frontend belum dibangun. Jalankan python run.py dari root project.")
    return FileResponse(WEB_ROOT / "index.html")
