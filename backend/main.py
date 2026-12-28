import ast
import asyncio
import base64
import json
import logging
import math
import os
import re
import sys
import threading
from uuid import uuid4
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Literal, Optional
from urllib.parse import quote, urljoin, urlsplit

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.storage import connect, create_schema, database_location, lock_postgres_schema, postgres_dsn, postgres_pool
from backend.system_resources import SystemResources
from backend.traffic_analysis import (
    CLASS_NAMES, DIRECTIONS, DJ_LIMIT, Calibration, Direction, Road, TrafficConfig,
    camera_coordinates, nearby_alternative, road_metrics, vehicle_counts,
)

BASE_URL = "https://cctv.jogjaprov.go.id"
API_URL = f"{BASE_URL}/api/v1"
SECONDARY_BASE_URL = "https://cctv.jogjakota.go.id"
SECONDARY_STREAM_HOST = "cctvjss.jogjakota.go.id"
STREAM_ROOT = "/cctv-proxy/"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "indotraffic_yolo26s_960.onnx"
DB_PATH = Path(os.environ.get("TRAFFIC_DB_PATH", Path(__file__).resolve().parent / "traffic.sqlite3"))
IMAGE_SIZE = 960


def rectangle_region(x, y, width, height):
    return {"points": [{"x": px, "y": py} for px, py in (
        (x, y), (x + width, y), (x + width, y + height), (x, y + height))]}


DEFAULT_REGION = rectangle_region(0.25, 0.25, 0.5, 0.5)
MONITORING_FRAME_FRESHNESS = 6.0
logger = logging.getLogger("uvicorn.error")
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "user_agent;Mozilla/5.0 (compatible; ArusJogja/1.0)",
)
# Nama koridor, kelompok arah, tipe jalan, dan ID kamera pada katalog Pemkot.
CAMERA_ROUTES = {
    "jalan-magelang": ("Jalan Magelang", "Utara", "4/2-T", "250"),
    "jalan-tugu": ("Jalan Tugu", "Utara", "4/2-T", "431"),
    "jalan-kaliurang": ("Jalan Kaliurang", "Utara", "2/2-TT", "228"),
    "jalan-affandi": ("Jalan Affandi", "Utara", "4/2-T", "205"),
    "jalan-adisucipto": ("Jalan Adisucipto", "Timur", "4/2-T", "227"),
    "jalan-gedong-kuning": ("Jalan Gedong Kuning", "Timur", "2/2-TT", "237"),
    "jalan-simpang-rejo-winangun": ("Jalan Simpang Rejo Winangun", "Timur", "2/2-TT", "232"),
    "jalan-giwangan": ("Jalan Giwangan", "Selatan", "2/2-TT", "522"),
    "jalan-wirosaban": ("Jalan Wirosaban", "Selatan", "2/2-TT", "467"),
    "jalan-imogiri-barat": ("Jalan Imogiri Barat", "Selatan", "2/2-TT", "396"),
    "jalan-parangtritis": ("Jalan Parangtritis", "Selatan", "2/2-TT", "157"),
    "jalan-bantul": ("Jalan Bantul", "Barat", "4/2-T", "9"),
    "jalan-bugisan": ("Jalan Bugisan", "Barat", "2/2-TT", "174"),
    "jalan-wirobrajan": ("Jalan Wirobrajan", "Barat", "4/2-T", "25"),
    "jalan-godean": ("Jalan Godean", "Barat", "4/2-T", "900"),
    "jalan-juadi": ("Jalan Juadi", "Utara", "Tipe jalan belum diketahui", "443"),
    "simpang-glagahsari": ("Simpang Glagahsari", "Timur", "Tipe jalan belum diketahui", "130"),
    "simpang-gambiran-view-timur": ("Simpang Gambiran View Timur", "Timur", "Tipe jalan belum diketahui", "398"),
}
PROVINCIAL_POINTS = {
}

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
COREML_PROVIDER = "CoreMLExecutionProvider"


def preload_cuda():
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        try:
            # ONNX Runtime's NVIDIA wheels provide CUDA/cuDNN in site-packages.
            preload(directory="")
        except (OSError, RuntimeError, ImportError) as exc:
            logger.warning("Gagal memuat library CUDA dari paket NVIDIA: %s", exc)


def create_inference_session():
    device = os.environ.get("TRAFFIC_INFERENCE_DEVICE", "auto").strip().lower()
    preferred = {
        "auto": [CUDA_PROVIDER, COREML_PROVIDER] if sys.platform == "darwin" else [CUDA_PROVIDER],
        "cuda": [CUDA_PROVIDER],
        "coreml": [COREML_PROVIDER],
        "cpu": [],
    }
    if device not in preferred:
        raise ValueError("TRAFFIC_INFERENCE_DEVICE harus auto, cuda, coreml, atau cpu.")

    available = ort.get_available_providers() if preferred[device] else []
    cpu_session = None
    for provider in preferred[device]:
        if provider not in available:
            if device != "auto":
                logger.warning("Provider %s tidak tersedia; inferensi memakai CPU.", provider)
            continue

        if provider == CUDA_PROVIDER:
            preload_cuda()
            providers = [provider, CPU_PROVIDER]
        else:
            providers = [(provider, {"MLComputeUnits": "CPUAndGPU"}), CPU_PROVIDER]

        try:
            session = ort.InferenceSession(str(MODEL_PATH), providers=providers)
        except Exception as exc:
            logger.warning("Inisialisasi %s gagal: %s", provider, exc)
        else:
            # ONNX Runtime can return a CPU session instead of raising.
            if provider in session.get_providers():
                logger.info("Provider inferensi ONNX: %s", provider)
                return session
            logger.warning("Provider %s tidak aktif.", provider)
            cpu_session = session

    if cpu_session is None:
        cpu_session = ort.InferenceSession(str(MODEL_PATH), providers=[CPU_PROVIDER])
    logger.info("Provider inferensi ONNX: %s", CPU_PROVIDER)
    return cpu_session


def validate_detector(model):
    input_tensor = model.get_inputs()[0]
    output_shape = model.get_outputs()[0].shape
    names = ast.literal_eval(model.get_modelmeta().custom_metadata_map.get('names', '{}'))
    if (input_tensor.shape != [1, 3, IMAGE_SIZE, IMAGE_SIZE] or output_shape != [1, 4 + len(CLASS_NAMES), 18900]
            or names != dict(enumerate(CLASS_NAMES))):
        raise RuntimeError(f'Model {MODEL_PATH.name} tidak cocok dengan ukuran dan kelas detektor V2.')
    return input_tensor.name


@asynccontextmanager
async def lifespan(app: FastAPI):
    new_tracker()
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(8, connect=3, read=8, write=5, pool=3),
        follow_redirects=False,
    )
    app.state.details = {}
    app.state.snapshots = {}
    app.state.snapshot_locks = {}
    app.state.secondary_catalog = None
    app.state.workers = {}
    app.state.workers_lock = asyncio.Lock()
    app.state.monitoring_lock = asyncio.Lock()
    app.state.monitoring_watchdogs = {}
    try:
        app.state.model = create_inference_session()
        app.state.model_input = validate_detector(app.state.model)
        app.state.inference_lock = threading.Lock()
        initialize_database()
        with postgres_pool(postgres_dsn()) as pool:
            app.state.database_pool = pool
            app.state.system_resources = SystemResources()
            try:
                yield
            finally:
                tasks = [worker.task for worker in app.state.workers.values() if worker.task and not worker.task.done()]
                tasks.extend(task for task in app.state.monitoring_watchdogs.values() if not task.done())
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                app.state.system_resources.close()
                app.state.database_pool = None
    finally:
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


@app.get("/api/system/resources")
def system_resource_status(response: Response):
    response.headers["Cache-Control"] = "no-store"
    providers = app.state.model.get_providers()
    accelerator = next((provider for provider in providers if provider in (CUDA_PROVIDER, COREML_PROVIDER)), None)
    return {
        **app.state.system_resources.sample(),
        "inference_mode": "gpu" if accelerator else "cpu",
        "inference_provider": accelerator or CPU_PROVIDER,
        "database_location": database_location(postgres_dsn()),
    }


def database():
    dsn = postgres_dsn()
    pool = getattr(app.state, "database_pool", None) if dsn else None
    return connect(DB_PATH, dsn, pool)


def initialize_database():
    dsn = postgres_dsn()
    with connect(DB_PATH, dsn) as connection:
        if dsn:
            # Serialize schema creation with the settings importer.
            lock_postgres_schema(connection)
        else:
            connection.execute("BEGIN IMMEDIATE")
        create_schema(connection, bool(dsn))
        if not connection.execute('SELECT 1 FROM traffic_settings WHERE id=1').fetchone():
            path = os.environ.get('TRAFFIC_ANALYSIS_CONFIG')
            config = TrafficConfig.model_validate_json(Path(path).read_text(encoding='utf-8')) if path else TrafficConfig()
            for slug, road in config.roads.items():
                if slug not in CAMERA_ROUTES:
                    raise ValueError(f'Koridor konfigurasi analisis tidak dikenal: {slug}')
                if road.roi:
                    validate_polygon({'points': road.model_dump()['roi']})
            connection.execute('INSERT INTO traffic_settings(id,config) VALUES(1,?)', (config.model_dump_json(),))
        connection.execute(
            "INSERT INTO monitoring_batches(batch_id,requested_at,started_at,stopped_at,status) "
            "SELECT batch_id,MIN(started_at),MIN(started_at),MAX(stopped_at), "
            "CASE WHEN SUM(CASE WHEN status='recording' THEN 1 ELSE 0 END)>0 THEN 'recording' "
            "WHEN SUM(CASE WHEN status IN ('interrupted','source_changed') THEN 1 ELSE 0 END)>0 THEN 'interrupted' "
            "ELSE 'stopped' END FROM recording_sessions WHERE batch_id IS NOT NULL GROUP BY batch_id "
            "ON CONFLICT(batch_id) DO NOTHING"
        )
        now = datetime.now(timezone.utc).isoformat()
        connection.execute(
            "UPDATE recording_sessions SET status='interrupted', stopped_at=? WHERE status='recording'",
            (now,),
        )
        connection.execute(
            "UPDATE monitoring_batches SET status='interrupted',stopped_at=? "
            "WHERE status IN ('preparing','recording','paused')",
            (now,),
        )
        connection.execute(
            "UPDATE monitoring_pauses SET resumed_at=? WHERE resumed_at IS NULL "
            "AND batch_id IN (SELECT batch_id FROM monitoring_batches WHERE status='interrupted')",
            (now,),
        )
        connection.execute(
            "UPDATE recording_sessions SET status='interrupted',stopped_at=? "
            "WHERE batch_id IN (SELECT batch_id FROM monitoring_batches WHERE status='interrupted') "
            "AND status NOT IN ('stopped','interrupted')",
            (now,),
        )


def saved_region(connection, slug: str, source: str) -> Optional[dict]:
    row = connection.execute(
        'SELECT x,y,width,height,points_json FROM camera_regions WHERE slug=? AND source=?', (slug, source)
    ).fetchone()
    if not row:
        return None
    if row['points_json'] is not None:
        return {'points': json.loads(row['points_json'])}
    return rectangle_region(row['x'], row['y'], row['width'], row['height'])


def get_region(slug: str, source: str) -> dict:
    with database() as connection:
        return saved_region(connection, slug, source) or DEFAULT_REGION.copy()


def load_traffic_config(connection, for_update=False) -> TrafficConfig:
    query = 'SELECT config FROM traffic_settings WHERE id=1'
    if for_update and postgres_dsn():
        query += ' FOR UPDATE'
    return TrafficConfig.model_validate_json(connection.execute(query).fetchone()['config'])


def save_region(slug: str, source: str, region: dict):
    xs, ys = zip(*((p['x'], p['y']) for p in region['points']))
    with database() as connection:
        connection.execute(
            "INSERT INTO camera_regions(slug,source,x,y,width,height,points_json) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(slug,source) DO UPDATE SET x=excluded.x,y=excluded.y,"
            "width=excluded.width,height=excluded.height,points_json=excluded.points_json",
            (slug, source, min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys), json.dumps(region['points'])),
        )


def start_recording_row(slug: str, source: str, batch_id: Optional[str] = None, status: str = "recording", direction: Optional[str] = None, region: Optional[dict] = None) -> int:
    with database() as connection:
        returning = ' RETURNING id' if postgres_dsn() else ''
        cursor = connection.execute(
            "INSERT INTO recording_sessions(slug,source,started_at,status,batch_id,count_direction,analysis_roi) VALUES(?,?,?,?,?,?,?)" + returning,
            (slug, source, datetime.now(timezone.utc).isoformat(), status, batch_id, direction, json.dumps(region['points']) if region else None),
        )
        return cursor.fetchone()['id'] if returning else cursor.lastrowid


def create_monitoring_batch(batch_id: str, config: Optional[TrafficConfig] = None, locations: Optional[dict] = None):
    with database() as connection:
        connection.execute(
            "INSERT INTO monitoring_batches(batch_id,requested_at,status,analysis_config,count_method,camera_locations) VALUES(?,?,'preparing',?,'area_direction',?)",
            (batch_id, datetime.now(timezone.utc).isoformat(), (config or load_traffic_config(connection)).session_snapshot(), json.dumps(locations or {})),
        )


def recording_batch_id(recording_id: int) -> Optional[str]:
    with database() as connection:
        row = connection.execute("SELECT batch_id FROM recording_sessions WHERE id=?", (recording_id,)).fetchone()
    return row["batch_id"] if row else None


def monitoring_camera_rows(batch_id: str) -> list[dict]:
    with database() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT id,slug,status FROM recording_sessions WHERE batch_id=?", (batch_id,)
        )]


def set_monitoring_camera_status(recording_id: int, status: str):
    resumed_batch = None
    resumed_ids = []
    with database() as connection:
        session = connection.execute(
            "SELECT batch_id,status FROM recording_sessions WHERE id=?", (recording_id,)
        ).fetchone()
        if not session or not session["batch_id"]:
            return

        batch_id = session["batch_id"]
        if session["status"] != status:
            connection.execute("UPDATE recording_sessions SET status=? WHERE id=?", (status, recording_id))
        batch = connection.execute(
            "SELECT status FROM monitoring_batches WHERE batch_id=?", (batch_id,)
        ).fetchone()
        if not batch:
            return

        if status in ("error", "preparing") and batch["status"] == "recording":
            now = datetime.now(timezone.utc).isoformat()
            connection.execute("UPDATE monitoring_batches SET status='paused' WHERE batch_id=?", (batch_id,))
            connection.execute(
                "UPDATE recording_sessions SET status='ready' WHERE batch_id=? AND status='recording'",
                (batch_id,),
            )
            connection.execute(
                "INSERT INTO monitoring_pauses(batch_id,paused_at) VALUES(?,?)", (batch_id, now)
            )
        elif status == "ready" and batch["status"] in ("preparing", "paused"):
            camera_rows = [dict(row) for row in connection.execute(
                "SELECT id,slug,status FROM recording_sessions WHERE batch_id=?", (batch_id,)
            )]
            all_fresh = all(
                row["status"] in ("ready", "recording")
                and (worker := getattr(app.state, "workers", {}).get(row["slug"])) is not None
                and worker.recording_id == row["id"]
                and worker.status == "live"
                and worker.last_frame_at is not None
                and monotonic() - worker.last_frame_at <= MONITORING_FRAME_FRESHNESS
                for row in camera_rows
            )
            if camera_rows and all_fresh:
                now = datetime.now(timezone.utc).isoformat()
                connection.execute(
                    "UPDATE monitoring_batches SET status='recording',started_at=COALESCE(started_at,?) "
                    "WHERE batch_id=?", (now, batch_id)
                )
                connection.execute(
                    "UPDATE monitoring_pauses SET resumed_at=? WHERE batch_id=? AND resumed_at IS NULL",
                    (now, batch_id),
                )
                connection.execute(
                    "UPDATE recording_sessions SET status='recording' WHERE batch_id=? AND status='ready'",
                    (batch_id,),
                )
                resumed_batch = batch_id
                resumed_ids = [row["id"] for row in camera_rows]

    if resumed_batch:
        for worker in getattr(app.state, "workers", {}).values():
            if worker.recording_id in resumed_ids:
                worker.centers.clear()


def batch_is_counting(recording_id: int) -> bool:
    with database() as connection:
        row = connection.execute(
            "SELECT sessions.status, sessions.batch_id, batches.status AS batch_status "
            "FROM recording_sessions AS sessions LEFT JOIN monitoring_batches AS batches "
            "ON batches.batch_id=sessions.batch_id WHERE sessions.id=?", (recording_id,)
        ).fetchone()
    return bool(row and (row["batch_status"] == "recording" if row["batch_id"] else row["status"] == "recording"))


def monitoring_pause_seconds(batch_id: str, stopped_at: Optional[str] = None) -> int:
    end = stopped_at or datetime.now(timezone.utc).isoformat()
    with database() as connection:
        intervals = [dict(row) for row in connection.execute(
            "SELECT paused_at,resumed_at FROM monitoring_pauses WHERE batch_id=?", (batch_id,)
        )]
    total = 0
    for interval in intervals:
        resumed = interval["resumed_at"] or end
        total += max(0, int((datetime.fromisoformat(resumed) - datetime.fromisoformat(interval["paused_at"])).total_seconds()))
    return total


def stop_monitoring_batch(batch_id: str, status: str = "stopped"):
    now = datetime.now(timezone.utc).isoformat()
    with database() as connection:
        connection.execute(
            "UPDATE monitoring_batches SET status=?,stopped_at=? WHERE batch_id=?",
            (status, now, batch_id),
        )
        connection.execute(
            "UPDATE recording_sessions SET status=?,stopped_at=? WHERE batch_id=? "
            "AND status NOT IN ('stopped','interrupted')",
            (status, now, batch_id),
        )
        connection.execute(
            "UPDATE monitoring_pauses SET resumed_at=? WHERE batch_id=? AND resumed_at IS NULL",
            (now, batch_id),
        )


def stop_recording_row(recording_id: int, status: str = "stopped"):
    with database() as connection:
        connection.execute(
            "UPDATE recording_sessions SET status=?,stopped_at=? WHERE id=? AND status='recording'",
            (status, datetime.now(timezone.utc).isoformat(), recording_id),
        )


def update_recording_source(recording_id: int, source: str):
    with database() as connection:
        connection.execute('UPDATE recording_sessions SET source=?,analysis_roi=NULL,count_direction=NULL WHERE id=? AND source<>?', (source, recording_id, source))


def save_crossing(recording_id: int, track_id: int, class_name: str, direction: str) -> bool:
    with database() as connection:
        cursor = connection.execute(
            "INSERT INTO crossings(session_id,track_id,class_name,direction,crossed_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(session_id,track_id) DO NOTHING",
            (recording_id, track_id, class_name, direction, datetime.now(timezone.utc).isoformat()),
        )
        return cursor.rowcount == 1


def recording_snapshot(slug: str):
    with database() as connection:
        row = connection.execute(
            "SELECT * FROM recording_sessions WHERE slug=? ORDER BY id DESC LIMIT 1", (slug,)
        ).fetchone()
        if not row:
            return None
        events = connection.execute(
            "SELECT class_name,COUNT(*) AS total FROM crossings WHERE session_id=? GROUP BY class_name",
            (row["id"],),
        )
        counts = vehicle_counts({event['class_name']: event['total'] for event in events})
    session = dict(row)
    session["crossed_counts"] = counts
    session["total_vehicles"] = sum(counts.values())
    return session


def monitoring_snapshot(batch_id: Optional[str] = None):
    with database() as connection:
        query = "SELECT * FROM monitoring_batches"
        if batch_id:
            batch = connection.execute(query + " WHERE batch_id=?", (batch_id,)).fetchone()
        else:
            batch = connection.execute(query + " ORDER BY requested_at DESC LIMIT 1").fetchone()
        if not batch:
            return {"active": False, "status": "empty", "batch_id": None, "requested_at": None, "started_at": None, "stopped_at": None, "cameras": []}
        batch = dict(batch)
        sessions = [dict(row) for row in connection.execute(
            "SELECT * FROM recording_sessions WHERE batch_id=? ORDER BY started_at", (batch["batch_id"],)
        )]
        counts_by_session = {}
        for row in connection.execute(
            "SELECT session_id,class_name,COUNT(*) AS total FROM crossings "
            "WHERE session_id IN (SELECT id FROM recording_sessions WHERE batch_id=?) "
            "GROUP BY session_id,class_name", (batch["batch_id"],)
        ):
            counts_by_session.setdefault(row["session_id"], {})[row["class_name"]] = row["total"]
        open_pause = connection.execute(
            "SELECT paused_at FROM monitoring_pauses WHERE batch_id=? AND resumed_at IS NULL ORDER BY id DESC LIMIT 1",
            (batch["batch_id"],),
        ).fetchone()

    active = batch["status"] in ("preparing", "recording", "paused")
    paused_seconds = monitoring_pause_seconds(batch["batch_id"], batch["stopped_at"])
    end_time = batch["stopped_at"] or datetime.now(timezone.utc).isoformat()
    active_seconds = 0
    if batch["started_at"]:
        active_seconds = max(0, int((datetime.fromisoformat(end_time) - datetime.fromisoformat(batch["started_at"])).total_seconds()) - paused_seconds)
    cameras = []
    workers = getattr(app.state, "workers", {})
    locations = json.loads(batch['camera_locations']) if batch['camera_locations'] else {}
    for session in sessions:
        counts = vehicle_counts(counts_by_session.get(session["id"], {}))
        worker = workers.get(session["slug"])
        cameras.append({
            "slug": session["slug"],
            "source": session["source"],
            "location": locations.get(session['slug']),
            "count_direction": session['count_direction'],
            "status": worker.status if worker and worker.recording_id == session["id"] else session["status"],
            "counting_status": session["status"],
            "error": worker.error if worker and worker.recording_id == session["id"] else None,
            "visible_counts": worker.counts if worker and worker.recording_id == session["id"] else {name: 0 for name in CLASS_NAMES},
            "crossed_counts": counts,
            "total_vehicles": sum(counts.values()),
        })
    return {
        "active": active,
        "status": batch["status"],
        "batch_id": batch["batch_id"],
        "requested_at": batch["requested_at"],
        "started_at": batch["started_at"],
        "stopped_at": batch["stopped_at"],
        "paused_since": open_pause["paused_at"] if open_pause else None,
        "paused_seconds": paused_seconds,
        "active_seconds": active_seconds,
        "count_method": batch['count_method'],
        "cameras": cameras,
    }


def monitoring_history(limit: int = 30, offset: int = 0):
    with database() as connection:
        batches = [row["batch_id"] for row in connection.execute(
            "SELECT batch_id FROM monitoring_batches ORDER BY requested_at DESC LIMIT ? OFFSET ?", (limit, offset)
        )]

    history = []
    for batch_id in batches:
        snapshot = monitoring_snapshot(batch_id)
        counts = {name: 0 for name in CLASS_NAMES}
        for camera in snapshot["cameras"]:
            for name, count in camera["crossed_counts"].items():
                counts[name] += count
        history.append({
            key: snapshot[key]
            for key in ("batch_id", "requested_at", "started_at", "stopped_at", "status", "active", "paused_since", "paused_seconds", "active_seconds", "count_method")
        } | {
            "camera_count": len(snapshot["cameras"]),
            "crossed_counts": counts,
            "total_vehicles": sum(counts.values()),
        })
    return history


async def watch_monitoring_batch(batch_id: str):
    while True:
        try:
            snapshot = monitoring_snapshot(batch_id)
            if not snapshot["active"]:
                return
            now = monotonic()
            for session in monitoring_camera_rows(batch_id):
                worker = app.state.workers.get(session["slug"])
                fresh = bool(
                    worker
                    and worker.recording_id == session["id"]
                    and worker.status == "live"
                    and worker.last_frame_at is not None
                    and now - worker.last_frame_at <= MONITORING_FRAME_FRESHNESS
                )
                if fresh and session["status"] in ("preparing", "error"):
                    set_monitoring_camera_status(session["id"], "ready")
                elif not fresh and session["status"] in ("ready", "recording"):
                    if worker:
                        worker.status = "error"
                        worker.error = "Frame CCTV melewati batas kesegaran"
                    set_monitoring_camera_status(session["id"], "error")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("monitoring readiness watchdog failed batch_id=%s", batch_id)
        await asyncio.sleep(1)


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
        "source": "jogjaprov",
    }


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/cameras")
async def cameras():
    city, province = await asyncio.gather(fallback_cameras(), provincial_points())
    selected = [province[c['slug']] if c['slug'] in province else c for c in city]
    return {"cameras": selected, "source": "mixed" if province else "jogjakota"}


async def provincial_points():
    if not PROVINCIAL_POINTS:
        return {}
    cached = app.state.details.get('provincial_points')
    if cached and cached[0] > monotonic():
        return cached[1]
    matched = {}
    try:
        data = await get_json(f"{API_URL}/location-pins", params={
            'filter[disabled]': 'false', 'filter[has_slug]': 'true',
            'fields[location-pins]': 'slug,name,alias_name,stream_url,lat,lng,connected',
        })
        by_slug = {item['attributes']['slug']: item for item in data.get('data', [])}
        for slug, aliases in PROVINCIAL_POINTS.items():
            for alias in aliases:
                item = by_slug.get(alias)
                if not item:
                    continue
                url = item['attributes'].get('stream_url') or ''
                parsed = urlsplit(url)
                if parsed.scheme != 'https' or parsed.netloc != 'cctv.jogjaprov.go.id' or not parsed.path.startswith(STREAM_ROOT):
                    continue
                camera = map_camera(item)
                name, approach, road_type, _ = CAMERA_ROUTES[slug]
                matched[slug] = {**camera, 'slug': slug, 'name': name, 'approach': approach,
                    'road_type': road_type, 'camera_title': camera['name'], 'available': True,
                    'entry_direction': f"{road_type} · {camera['name']}", 'stream_url': url,
                    'fallback': False}
                break
    except HTTPException:
        pass
    app.state.details['provincial_points'] = (monotonic() + (300 if matched else 60), matched)
    return matched


async def secondary_catalog() -> list[dict]:
    cached = app.state.secondary_catalog
    if cached and cached[0] > monotonic():
        return cached[1]
    data = await get_json(f"{SECONDARY_BASE_URL}/home/getdata", headers={
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Referer": f"{SECONDARY_BASE_URL}/",
        "X-Requested-With": "XMLHttpRequest",
    })
    if not isinstance(data, list):
        raise HTTPException(502, "Katalog kamera Jogjakota tidak valid")
    app.state.secondary_catalog = (monotonic() + 300, data)
    return data


def fallback_map_camera(slug: str, item: dict) -> dict:
    name, approach, road_type, camera_id = CAMERA_ROUTES[slug]
    title = item.get("cctv_title")
    return {
        "id": item.get("cctv_id"),
        "slug": slug,
        "name": name,
        "road_type": road_type,
        "camera_title": title,
        "available": bool(item.get("cctv_link")),
        "group": "ATCS Kota Yogyakarta",
        "connected": item.get("cctv_status") == "0",
        "featured": False,
        "lat": float(item["cctv_latitude"]) if item.get("cctv_latitude") else None,
        "lng": float(item["cctv_longitude"]) if item.get("cctv_longitude") else None,
        "categories": ["ATCS"],
        "approach": approach,
        "entry_direction": f"{road_type} · {title or ('Kamera tidak ada di katalog' if camera_id else 'Belum ada titik CCTV terverifikasi')}",
        "source": "jogjakota",
    }


def fallback_cameras_from_catalog(items: list[dict]) -> list[dict]:
    by_id = {str(item['cctv_id']): item for item in items}
    return [
        fallback_map_camera(slug, by_id.get(camera_id, {}))
        for slug, (_, _, _, camera_id) in CAMERA_ROUTES.items()
    ]


async def fallback_cameras() -> list[dict]:
    return fallback_cameras_from_catalog(await secondary_catalog())


async def fallback_camera_detail(slug: str) -> dict:
    if slug not in CAMERA_ROUTES or not (camera_id := CAMERA_ROUTES[slug][3]):
        raise HTTPException(404, "Titik CCTV belum tersedia untuk koridor ini")
    items = await secondary_catalog()
    item = next((entry for entry in items if str(entry.get("cctv_id")) == camera_id), None)
    if not item:
        raise HTTPException(404, "Kamera pengganti tidak ditemukan di katalog Jogjakota")
    stream_url = item.get("cctv_link", "")
    parsed = urlsplit(stream_url)
    stream_root = {"431": "/margo-utomo/", "443": "/kotabaru/"}.get(camera_id, "/atcs/")
    if parsed.scheme != "https" or parsed.hostname != SECONDARY_STREAM_HOST or not parsed.path.startswith(stream_root):
        raise HTTPException(502, "URL stream kamera cadangan tidak valid")
    return {
        **fallback_map_camera(slug, item),
        "description": None,
        "stream_url": stream_url,
        "fallback": True,
    }


async def camera_detail(slug: str, source: Optional[Literal["jogjaprov", "jogjakota"]] = None) -> dict:
    if slug in PROVINCIAL_POINTS and source != "jogjakota":
        point = (await provincial_points()).get(slug)
        if point:
            return point
    if source == "jogjaprov":
        raise HTTPException(404, "Sumber tidak terdaftar untuk koridor ini")
    return await fallback_camera_detail(slug)


@app.get("/api/cameras/{slug}")
async def camera(slug: str, source: Optional[Literal["jogjaprov", "jogjakota"]] = None):
    return await camera_detail(slug, source)


def capture_frame(stream_url: str):
    cap = open_capture(stream_url)
    try:
        return read_frame(cap)
    finally:
        cap.release()


def encode_thumbnail(frame):
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest > 960:
        scale = 960 / longest
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 62])


@app.get("/api/cameras/{slug}/snapshot.jpg")
async def camera_snapshot(
    slug: str,
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak ditemukan")
    detail = await camera_detail(slug, source)
    key = (slug, detail["source"])
    cached = app.state.snapshots.get(key)
    if cached and cached[0] > monotonic():
        return Response(cached[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    lock = app.state.snapshot_locks.setdefault(key, asyncio.Lock())
    async with lock:
        cached = app.state.snapshots.get(key)
        if cached and cached[0] > monotonic():
            return Response(cached[1], media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        frame = await run_in_threadpool(capture_frame, detail["stream_url"])
        ok, image = await run_in_threadpool(encode_thumbnail, frame)
        if not ok:
            raise HTTPException(502, "Thumbnail kamera tidak dapat dibuat")
        body = image.tobytes()
        app.state.snapshots[key] = (monotonic() + 8, body)
        return Response(body, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def open_capture(stream_url: str):
    try:
        cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000,
        ])
    except cv2.error as exc:
        raise HTTPException(502, "Stream kamera tidak dapat dibuka") from exc
    if not cap.isOpened():
        cap.release()
        raise HTTPException(502, "Stream kamera tidak dapat dibuka")
    return cap


def read_frame(cap):
    try:
        ok, frame = cap.read()
    except cv2.error as exc:
        raise HTTPException(502, "Gagal membaca frame CCTV") from exc
    if not ok or frame is None:
        raise HTTPException(502, "Frame kamera tidak tersedia")
    return frame


def read_sample(cap, frame_step):
    # HLS can deliver a whole segment at once. Skip by source frame count,
    # not by how many frames the decoder can drain before a wall-clock deadline.
    for _ in range(frame_step - 1):
        if not cap.grab():
            raise HTTPException(502, "Frame kamera tidak tersedia")
    return read_frame(cap)


def detect_frame(frame, confidence: float, captured_at: str):
    height, width = frame.shape[:2]
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    pad_x = (IMAGE_SIZE - resized_width) / 2
    pad_y = (IMAGE_SIZE - resized_height) / 2
    left, top = round(pad_x - 0.1), round(pad_y - 0.1)
    right, bottom = IMAGE_SIZE - resized_width - left, IMAGE_SIZE - resized_height - top
    image = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0

    with app.state.inference_lock:
        started = monotonic()
        output = app.state.model.run(None, {app.state.model_input: tensor})[0][0].T
        inference_ms = (monotonic() - started) * 1000

    boxes = output[:, :4]
    scores = output[:, 4:]
    confidences = scores.max(axis=1)
    keep = confidences >= confidence
    boxes, class_ids, confidences = boxes[keep], scores[keep].argmax(axis=1), confidences[keep]
    counts = {name: 0 for name in CLASS_NAMES}
    detections = []
    for class_id in np.unique(class_ids):
        class_keep = np.flatnonzero(class_ids == class_id)
        xywh = []
        for x, y, box_width, box_height in boxes[class_keep]:
            xywh.append([float(x - box_width / 2), float(y - box_height / 2), float(box_width), float(box_height)])
        selected = cv2.dnn.NMSBoxes(xywh, confidences[class_keep].tolist(), confidence, 0.45)
        for index in np.asarray(selected).reshape(-1):
            x, y, box_width, box_height = xywh[index]
            box = [
                max(0.0, min(width, (x - left) / scale)),
                max(0.0, min(height, (y - top) / scale)),
                max(0.0, min(width, (x + box_width - left) / scale)),
                max(0.0, min(height, (y + box_height - top) / scale)),
            ]
            class_id = int(class_id)
            score = float(confidences[class_keep[index]])
            name = CLASS_NAMES[class_id]
            counts[name] += 1
            detections.append({
                "class_id": class_id,
                "class_name": name,
                "confidence": round(score, 4),
                "bbox_xyxy": [round(value, 1) for value in box],
            })

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    return {
        "captured_at": captured_at,
        "image": {"width": width, "height": height},
        "inference_ms": round(inference_ms, 1),
        "counts": counts,
        "detections": detections,
    }


@app.get("/api/cameras/{slug}/detections")
async def detections(
    slug: str,
    conf: float = Query(0.25, ge=0, le=1),
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak tersedia untuk deteksi")
    detail = await camera_detail(slug, source)
    try:
        frame = await run_in_threadpool(capture_frame, detail["stream_url"])
    except HTTPException:
        if detail.get("fallback"):
            raise
        detail = await fallback_camera_detail(slug)
        app.state.details[slug] = (monotonic() + 300, detail)
        frame = await run_in_threadpool(capture_frame, detail["stream_url"])
    captured_at = datetime.now(timezone.utc).isoformat()
    return await run_in_threadpool(detect_frame, frame, conf, captured_at)


class IouTracker:
    def __init__(self, max_age: int = 8, threshold: float = 0.3, next_id: int = 1):
        self.max_age = max_age
        self.threshold = threshold
        self.next_id = next_id
        self.tracks = {}

    @staticmethod
    def overlap(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return intersection / (area_a + area_b - intersection) if intersection else 0

    def update(self, detections):
        candidates = sorted(
            (
                (self.overlap(track["bbox_xyxy"], detection["bbox_xyxy"]), track_id, index)
                for track_id, track in self.tracks.items()
                for index, detection in enumerate(detections)
                if track["class_id"] == detection["class_id"]
            ),
            reverse=True,
        )
        matched_tracks, matched_detections = set(), set()
        ids = {}
        for overlap, track_id, index in candidates:
            if overlap < self.threshold:
                break
            if track_id not in matched_tracks and index not in matched_detections:
                matched_tracks.add(track_id)
                matched_detections.add(index)
                ids[index] = track_id
                self.tracks[track_id] = {**detections[index], "age": 0}

        for track_id in self.tracks.keys() - matched_tracks:
            self.tracks[track_id]["age"] += 1
        self.tracks = {track_id: track for track_id, track in self.tracks.items() if track["age"] <= self.max_age}

        tracked = []
        for index, detection in enumerate(detections):
            track_id = ids.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {**detection, "age": 0}
            tracked.append({**detection, "track_id": track_id})
        return tracked


class ByteTracker:
    def __init__(self, next_id):
        try:
            import supervision as sv
        except ImportError as exc:
            raise RuntimeError('Pasang supervision==0.25.1 untuk memakai ByteTrack.') from exc
        self.sv = sv
        self.tracker = sv.ByteTrack(frame_rate=5, lost_track_buffer=48)
        self.next_id = next_id
        self.ids = {}

    def update(self, detections):
        tracked = self.tracker.update_with_detections(self.sv.Detections(
            xyxy=np.asarray([d['bbox_xyxy'] for d in detections], dtype=np.float32).reshape(-1, 4),
            confidence=np.asarray([d['confidence'] for d in detections], dtype=np.float32),
            data={'index': np.arange(len(detections))},
        ))
        if not len(tracked):
            return []
        result = []
        for index, track in zip(tracked.data['index'], tracked.tracker_id):
            if track not in self.ids:
                self.ids[track] = self.next_id
                self.next_id += 1
            result.append({**detections[index], 'track_id': self.ids[track]})
        return result


def new_tracker(next_id=1):
    method = os.environ.get('TRAFFIC_TRACKER', 'iou')
    if method == 'bytetrack':
        return ByteTracker(next_id)
    if method == 'iou':
        return IouTracker(next_id=next_id)
    raise ValueError('TRAFFIC_TRACKER harus bernilai iou atau bytetrack.')


def draw_tracking(frame, detections, tracked, matching):
    def box_key(detection):
        return detection['class_id'], tuple(detection['bbox_xyxy'])

    track_ids = {box_key(detection): detection['track_id'] for detection in tracked}
    matching_ids = {detection['track_id'] for detection in matching}
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["bbox_xyxy"])
        track_id = track_ids.get(box_key(detection))
        searah = track_id in matching_ids
        color = (85, 235, 135) if searah else (200, 200, 200)
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        if track_id is not None:
            label += f' #{track_id}'
        if searah:
            label += ' | searah'
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame


def inside_region(point: tuple[float, float], region: dict) -> bool:
    contour = np.array([(p['x'], p['y']) for p in region['points']], dtype=np.float32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def enters_region(previous: Optional[tuple[float, float]], current: tuple[float, float], region: dict) -> bool:
    return previous is not None and not inside_region(previous, region) and inside_region(current, region)


DIRECTION_MIN_COSINE = math.cos(math.radians(70))


def moves_in_direction(points, direction, aspect_ratio=1.0):
    if len(points) < 4:
        return False
    first, last = points[0], points[-1]
    dx, dy = last[0] - first[0], last[1] - first[1]
    if max(abs(dx), abs(dy)) < .025:
        return False
    # Correct the angle for rectangular video frames before projecting movement.
    dx *= aspect_ratio
    length = math.hypot(dx, dy)
    forward_along_axis = (dx, dy, -dx, -dy)[DIRECTIONS.index(direction)]
    if forward_along_axis < DIRECTION_MIN_COSINE * length:
        return False
    ux, uy = dx / length, dy / length

    def delta(a, b):
        return (b[0] - a[0]) * aspect_ratio, b[1] - a[1]

    steps = [x * ux + y * uy for x, y in (delta(a, b) for a, b in zip(points, points[1:]))]
    forward = sum(step for step in steps if step > 0)
    if sum(step >= .001 for step in steps) < 3 or forward < 3 * -sum(step for step in steps if step < 0):
        return False
    # A turn or a single jump should not determine the entire track's direction.
    mid = len(points) // 2
    for x, y in (delta(first, points[mid]), delta(points[mid], last)):
        if x * ux + y * uy < .82 * math.hypot(x, y):
            return False
    return True


class CameraWorker:
    def __init__(self, slug: str, detail: dict):
        self.slug = slug
        self.detail = detail
        self.source = detail["source"]
        self.viewers = 0
        self.recording_id = None
        self.task = None
        self.status = "starting"
        self.error = None
        self.counts = {name: 0 for name in CLASS_NAMES}
        self.count_direction = None
        self.preview_direction = self.configured_direction()
        self.preview_region = self.configured_region()
        self.recording_region = None
        self.visible_direction = None
        self.tracker = new_tracker()
        self.centers = {}
        self.counted_track_ids = set()
        self.latest_jpeg = None
        self.frame_version = 0
        self.frame_size = None
        self.batch_ready = False
        self.last_frame_at = None

    @property
    def active(self):
        return self.viewers > 0 or self.recording_id is not None

    def configured_direction(self):
        if self.slug in CAMERA_ROUTES:
            with database() as connection:
                road = load_traffic_config(connection).roads.get(self.slug)
            if road and road.source == self.source and road.direction in DIRECTIONS:
                return road.direction
        return None

    def configured_region(self):
        with database() as connection:
            return saved_region(connection, self.slug, self.source)

    def update_tracks(self, tracked, width, height):
        direction = self.count_direction if self.recording_id else self.preview_direction
        region = self.recording_region if self.recording_id else self.preview_region
        counting = self.recording_id and direction and batch_is_counting(self.recording_id)
        self.visible_direction = direction
        self.counts = dict.fromkeys(CLASS_NAMES, 0)
        next_centers, matching = {}, []
        for detection in tracked:
            name, track_id = detection['class_name'], detection['track_id']
            if name not in CLASS_NAMES:
                continue
            left, _, right, bottom = detection['bbox_xyxy']
            point = ((left + right) / (2 * width), bottom / height)
            if not region or not inside_region(point, region):
                continue
            # Use a longer window at preview FPS so slower tracks can still cross the movement threshold.
            points = (*self.centers.get(track_id, ())[-11:], point)
            next_centers[track_id] = points
            if not direction or not moves_in_direction(points, direction, width / height):
                continue
            self.counts[name] += 1
            matching.append(detection)
            if counting and track_id not in self.counted_track_ids:
                save_crossing(self.recording_id, track_id, name, direction)
                self.counted_track_ids.add(track_id)
        self.centers = next_centers
        return matching

    def change_source(self, detail: dict):
        if detail["source"] == self.source:
            self.detail = detail
            return
        if self.recording_id:
            if recording_batch_id(self.recording_id):
                set_monitoring_camera_status(self.recording_id, "preparing")
                self.batch_ready = False
                update_recording_source(self.recording_id, detail["source"])
            else:
                stop_recording_row(self.recording_id, "source_changed")
                self.recording_id = None
        self.detail = detail
        self.source = detail["source"]
        self.count_direction = None
        self.preview_direction = self.configured_direction()
        self.preview_region = self.configured_region()
        self.recording_region = None
        self.visible_direction = None
        self.tracker = new_tracker(self.tracker.next_id)
        self.centers.clear()
        self.last_frame_at = None

    async def run(self):
        retry_delay = 1
        try:
            while self.active:
                cap = None
                connected_since = None
                try:
                    cap = await run_in_threadpool(open_capture, self.detail["stream_url"])
                    frame = await run_in_threadpool(read_frame, cap)
                    connected_since = monotonic()
                    self.tracker = new_tracker(self.tracker.next_id)
                    self.centers.clear()
                    source_fps = cap.get(cv2.CAP_PROP_FPS)
                    source_fps = source_fps if 0 < source_fps <= 120 else 0
                    fractional_step = 0.0
                    while self.active:
                        preview = self.viewers > 0
                        infer_started = monotonic()
                        result = await run_in_threadpool(
                            detect_frame, frame, 0.1 if isinstance(self.tracker, ByteTracker) else 0.25,
                            datetime.now(timezone.utc).isoformat()
                        )
                        self.last_frame_at = monotonic()
                        self.status, self.error = "live", None
                        if self.recording_id and not self.batch_ready:
                            set_monitoring_camera_status(self.recording_id, "ready")
                            self.batch_ready = True
                        tracked = self.tracker.update(result["detections"])
                        height, width = frame.shape[:2]
                        matching = self.update_tracks(tracked, width, height)
                        self.frame_size = {"width": width, "height": height}
                        if preview:
                            region = self.recording_region if self.recording_id else self.preview_region
                            detections_in_area = [d for d in result['detections'] if region and inside_region(
                                ((d['bbox_xyxy'][0] + d['bbox_xyxy'][2]) / (2 * width), d['bbox_xyxy'][3] / height), region)]
                            annotated = await run_in_threadpool(draw_tracking, frame, detections_in_area, tracked, matching)
                            ok, jpeg = await run_in_threadpool(
                                cv2.imencode, ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80]
                            )
                            if not ok:
                                raise HTTPException(502, "Frame tracking tidak dapat dikodekan")
                            self.latest_jpeg = jpeg.tobytes()
                            self.frame_version += 1
                        if not self.active:
                            break
                        interval = max(0.1 if preview else 0.2, monotonic() - infer_started)
                        step = 1
                        if source_fps:
                            budget = fractional_step + min(interval, 1.0) * source_fps
                            step = max(1, int(budget))
                            fractional_step = budget - int(budget)
                        frame = await run_in_threadpool(read_sample, cap, step)
                        await asyncio.sleep(max(0, infer_started + interval - monotonic()))
                except asyncio.CancelledError:
                    raise
                except HTTPException as exc:
                    self.status, self.error = "error", exc.detail
                    if self.recording_id:
                        set_monitoring_camera_status(self.recording_id, "error")
                        self.batch_ready = False
                    if connected_since and monotonic() - connected_since >= 30:
                        retry_delay = 1
                    if cap is not None:
                        await run_in_threadpool(cap.release)
                        cap = None
                    if self.detail.get("fallback"):
                        logger.warning(
                            "camera stream retry slug=%s source=%s error=%s retry_in=%ss",
                            self.slug, self.source, exc.detail, retry_delay,
                        )
                    else:
                        try:
                            previous_source = self.source
                            self.change_source(await fallback_camera_detail(self.slug))
                            app.state.details[self.slug] = (monotonic() + 300, self.detail)
                            retry_delay = 1
                            logger.warning(
                                "camera source switched slug=%s from=%s to=%s error=%s",
                                self.slug, previous_source, self.source, exc.detail,
                            )
                        except HTTPException as fallback_error:
                            self.error = f"{exc.detail}; fallback: {fallback_error.detail}"
                            logger.warning(
                                "camera stream retry slug=%s source=%s error=%s retry_in=%ss",
                                self.slug, self.source, self.error, retry_delay,
                            )
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 15)
                except Exception as exc:
                    self.status, self.error = "error", str(exc)
                    if self.recording_id:
                        set_monitoring_camera_status(self.recording_id, "error")
                        self.batch_ready = False
                    if connected_since and monotonic() - connected_since >= 30:
                        retry_delay = 1
                    if cap is not None:
                        await run_in_threadpool(cap.release)
                        cap = None
                    logger.exception(
                        "camera worker failed slug=%s source=%s retry_in=%ss",
                        self.slug, self.source, retry_delay,
                    )
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 15)
                finally:
                    if cap is not None:
                        await run_in_threadpool(cap.release)
        except asyncio.CancelledError:
            if self.recording_id:
                stop_recording_row(self.recording_id, "interrupted")
                self.recording_id = None
            raise
        finally:
            self.status = "idle"


async def get_worker(slug: str, detail: dict, acquire: bool = False, recording_id=None, direction=None, region=None):
    async with app.state.workers_lock:
        worker = app.state.workers.get(slug)
        if worker and not worker.active and worker.source != detail["source"]:
            worker = None
        if worker is None:
            worker = CameraWorker(slug, detail)
            app.state.workers[slug] = worker
        else:
            worker.change_source(detail) if not worker.active else None
        if acquire:
            worker.viewers += 1
        if recording_id is not None:
            worker.recording_id = recording_id
            worker.count_direction = direction if worker.source == detail['source'] else None
            worker.recording_region = region if worker.source == detail['source'] else None
            worker.batch_ready = False
            worker.counted_track_ids.clear()
            worker.centers.clear()
        if worker.task is None or worker.task.done():
            worker.task = asyncio.create_task(worker.run())
        return worker


async def release_worker(worker: CameraWorker):
    async with app.state.workers_lock:
        worker.viewers = max(0, worker.viewers - 1)


class RegionPoint(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class RectangleConfig(RegionPoint):
    width: float = Field(ge=0.03, le=1)
    height: float = Field(ge=0.03, le=1)


class RegionConfig(BaseModel):
    points: list[RegionPoint] = Field(min_length=3, max_length=64)


def validate_polygon(region):
    coords = [(p['x'], p['y']) for p in region['points']]
    if len(set(coords)) != len(coords):
        raise HTTPException(422, 'Setiap titik area harus berbeda.')
    edges = list(zip(coords, coords[1:] + coords[:1]))

    def cross(a, b, p):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])

    for i, (a, b) in enumerate(edges):
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            if any(max(min(a[k], b[k]), min(c[k], d[k])) > min(max(a[k], b[k]), max(c[k], d[k])) for k in (0, 1)):
                continue
            if cross(a,b,c)*cross(a,b,d) <= 0 and cross(c,d,a)*cross(c,d,b) <= 0:
                raise HTTPException(422, 'Garis area tidak boleh saling bersilangan.')
    if abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in edges)) < 1e-6:
        raise HTTPException(422, 'Area terlalu kecil atau titik-titiknya segaris.')


@app.get('/api/camera-grid/stream')
async def camera_grid_stream(camera: list[str] = Query(min_length=1, max_length=len(CAMERA_ROUTES))):
    sources = {}
    for value in camera:
        slug, _, source = value.partition(':')
        if slug not in CAMERA_ROUTES or source not in ('jogjaprov', 'jogjakota') or slug in sources:
            raise HTTPException(422, 'Pilihan kamera grid tidak valid.')
        sources[slug] = source

    async def subscribe(slug, source):
        detail = await camera_detail(slug, source)
        return await get_worker(slug, detail, acquire=True)

    async def events():
        workers, versions, failures = {}, {}, {}
        pending = {slug: asyncio.create_task(subscribe(slug, source)) for slug, source in sources.items()}
        heartbeat = monotonic()
        try:
            while True:
                now = monotonic()
                for slug, task in list(pending.items()):
                    if not task.done():
                        continue
                    del pending[slug]
                    try:
                        workers[slug] = task.result()
                    except Exception:
                        failures[slug] = now + 5
                        yield f'event: camera-error\ndata: {slug}\n\n'
                for slug, retry_at in list(failures.items()):
                    if now >= retry_at:
                        del failures[slug]
                        pending[slug] = asyncio.create_task(subscribe(slug, sources[slug]))
                for slug, worker in workers.items():
                    fresh = worker.status == 'live' and worker.last_frame_at is not None and now - worker.last_frame_at <= MONITORING_FRAME_FRESHNESS
                    if fresh and worker.latest_jpeg and versions.get(slug) != worker.frame_version:
                        versions[slug] = worker.frame_version
                        frame = base64.b64encode(worker.latest_jpeg).decode('ascii')
                        yield f'event: frame\ndata: {slug}:{frame}\n\n'
                    elif not fresh and (worker.status == 'error' or slug in versions) and versions.get(slug) != -1:
                        versions[slug] = -1
                        yield f'event: camera-error\ndata: {slug}\n\n'
                if now >= heartbeat:
                    yield ': heartbeat\n\n'
                    heartbeat = now + 10
                await asyncio.sleep(.25)
        finally:
            # StreamingResponse cancels its task group when the browser leaves the grid.
            import anyio
            with anyio.CancelScope(shield=True):
                for task in pending.values():
                    task.cancel()
                results = await asyncio.gather(*pending.values(), return_exceptions=True)
                await asyncio.gather(*(release_worker(worker) for worker in [*workers.values(), *results]
                                       if not isinstance(worker, BaseException)))

    return StreamingResponse(events(), media_type='text/event-stream', headers={
        'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no',
    })


@app.get("/api/cameras/{slug}/tracking.mjpeg")
async def tracking(
    slug: str,
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak tersedia untuk tracking")
    detail = await camera_detail(slug, source)
    worker = await get_worker(slug, detail, acquire=True)

    async def tracked_frames():
        last_version = -1
        try:
            while worker.active or worker.task and not worker.task.done():
                if worker.frame_version != last_version and worker.latest_jpeg:
                    last_version = worker.frame_version
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + worker.latest_jpeg + b"\r\n"
                await asyncio.sleep(0.05)
        finally:
            await release_worker(worker)

    return StreamingResponse(
        tracked_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "X-CCTV-Source": worker.source},
    )


@app.get("/api/cameras/{slug}/stats")
async def camera_stats(slug: str, source: Optional[Literal["jogjaprov", "jogjakota"]] = None):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak ditemukan")
    worker = app.state.workers.get(slug)
    session = recording_snapshot(slug)
    current_source = worker.source if worker else source or "jogjaprov"
    with database() as connection:
        region = saved_region(connection, slug, current_source)
    return {
        "status": worker.status if worker else "idle",
        "error": worker.error if worker else None,
        "source": current_source,
        "frame_size": worker.frame_size if worker else None,
        'region': worker.recording_region if worker and worker.recording_id else region,
        'saved_region': region,
        "visible_counts": worker.counts if worker else {name: 0 for name in CLASS_NAMES},
        "count_direction": worker.visible_direction if worker else None,
        'configured_direction': worker.preview_direction if worker else None,
        "recording": session,
        "recording_active": bool(worker and worker.recording_id),
    }


@app.put("/api/cameras/{slug}/region")
async def update_count_region(
    slug: str,
    config: RegionConfig | RectangleConfig,
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, 'Kamera tidak ditemukan.')
    worker = app.state.workers.get(slug)
    if worker and source and worker.source != source:
        raise HTTPException(409, 'Sumber kamera berubah. Buka ulang editor area.')
    selected_source = worker.source if worker else source or 'jogjaprov'
    region = rectangle_region(**config.model_dump()) if isinstance(config, RectangleConfig) else config.model_dump()
    if any(not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1) for p in region['points']):
        raise HTTPException(422, 'Area harus berada di dalam gambar.')
    validate_polygon(region)
    save_region(slug, selected_source, region)
    if worker:
        worker.preview_region = region
        if not worker.recording_id:
            worker.centers.clear()
    return {'region': region, 'source': selected_source}


@app.post("/api/cameras/{slug}/recording")
async def start_recording(
    slug: str,
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak ditemukan")
    latest = recording_snapshot(slug)
    if latest and latest["status"] == "recording":
        raise HTTPException(409, "Penghitungan kamera ini sudah berjalan")
    detail = await camera_detail(slug, source)
    with database() as connection:
        road = load_traffic_config(connection).roads.get(slug)
        region = saved_region(connection, slug, detail['source'])
    if not road or road.source != detail['source'] or road.direction not in DIRECTIONS or not region:
        raise HTTPException(409, 'Atur area deteksi dan arah kendaraan untuk sumber kamera ini.')
    recording_id = start_recording_row(slug, detail['source'], direction=road.direction, region=region)
    worker = await get_worker(slug, detail, recording_id=recording_id, direction=road.direction, region=region)
    update_recording_source(recording_id, worker.source)
    return {"recording_id": recording_id, "status": worker.status, "started": True}


@app.delete("/api/cameras/{slug}/recording")
async def stop_recording(slug: str):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, "Kamera tidak ditemukan")
    session = recording_snapshot(slug)
    if not session or session["status"] != "recording":
        raise HTTPException(409, "Tidak ada penghitungan aktif untuk kamera ini")
    stop_recording_row(session["id"])
    worker = app.state.workers.get(slug)
    if worker and worker.recording_id == session["id"]:
        worker.recording_id = None
    return {"recording_id": session["id"], "status": "stopped"}


@app.get("/api/monitoring")
async def monitoring_status(batch_id: Optional[str] = None):
    snapshot = monitoring_snapshot(batch_id)
    if batch_id and not snapshot["batch_id"]:
        raise HTTPException(404, "Sesi pemantauan tidak ditemukan")
    return snapshot


@app.get('/api/monitoring/sessions/{batch_id}/analysis')
def monitoring_analysis(batch_id: str):
    snapshot = monitoring_snapshot(batch_id)
    if not snapshot['batch_id']:
        raise HTTPException(404, 'Sesi pemantauan tidak ditemukan.')

    samples, counts = {}, {}
    with database() as connection:
        batch = connection.execute('SELECT analysis_config,camera_locations FROM monitoring_batches WHERE batch_id=?', (batch_id,)).fetchone()
        if not batch:
            raise HTTPException(404, 'Sesi pemantauan tidak ditemukan.')
        config = TrafficConfig.model_validate_json(batch['analysis_config']) if batch['analysis_config'] else TrafficConfig()
        locations = json.loads(batch['camera_locations']) if batch['camera_locations'] else {}
        for row in connection.execute(
            'SELECT id,slug,source,analysis_roi,count_direction FROM recording_sessions WHERE batch_id=?', (batch_id,)
        ):
            samples[row['slug']] = row
        for row in connection.execute(
            'SELECT s.slug,c.direction,c.class_name,COUNT(*) AS total FROM crossings c '
            'JOIN recording_sessions s ON s.id=c.session_id WHERE s.batch_id=? '
            'GROUP BY s.slug,c.direction,c.class_name', (batch_id,)
        ):
            counts.setdefault((row['slug'], row['direction']), {})[row['class_name']] = row['total']

    duration = snapshot['active_seconds']
    workers = getattr(app.state, 'workers', {})
    rows, weights = [], {}
    for slug in samples:
        sample = samples[slug]
        road = config.roads.get(slug)
        worker = workers.get(slug)
        row = {'slug': slug, 'name': CAMERA_ROUTES.get(slug, (slug,))[0]}
        if not batch['analysis_config']:
            row['status'] = 'legacy_session'
        elif not road or road.capacity_smp_hour is None:
            row['status'] = 'uncalibrated'
        elif snapshot['status'] not in ('recording', 'stopped') or (
            snapshot['active'] and (
                not worker or worker.recording_id != sample['id'] or worker.status != 'live'
                or worker.last_frame_at is None or monotonic() - worker.last_frame_at > MONITORING_FRAME_FRESHNESS
            )
        ):
            row['status'] = 'session_unavailable'
        elif duration < config.minimum_active_seconds:
            row['status'] = 'insufficient_duration'
        elif sample['source'] != road.source or (
            (sample['count_direction'] != road.direction or (snapshot['count_method'] == 'area_direction' and not sample['analysis_roi']))
            if snapshot['count_method'] in ('direction', 'area_direction') else
            road.roi_needs_confirmation or not sample['analysis_roi'] or json.loads(sample['analysis_roi']) != road.model_dump()['roi']
        ):
            row['status'] = 'calibration_mismatch'
        else:
            directional_counts = {name: counts.get((slug, road.direction), {}).get(name, 0) for name in road.factors}
            metrics = road_metrics(road, directional_counts, duration)
            weights[slug] = metrics['dj']
            row.update(metrics, status='evaluated', counts=directional_counts, direction=road.direction,
                       capacity_smp_hour=road.capacity_smp_hour, reference=road.reference)
        rows.append(row)

    approaches = {slug: info[1] for slug, info in CAMERA_ROUTES.items()}
    for row in rows:
        if row.get('potential_congestion'):
            alternative = nearby_alternative(locations, weights, row['slug'], approaches)
            if alternative:
                slug = alternative['road_slug']
                alternative['road_name'] = CAMERA_ROUTES.get(slug, (slug,))[0]
            row['nearby_alternative'] = alternative
    return {'batch_id': batch_id, 'session_status': snapshot['status'], 'active_seconds': duration,
            'minimum_active_seconds': config.minimum_active_seconds, 'dj_threshold': DJ_LIMIT, 'roads': rows}


@app.get('/api/traffic-calibration')
def traffic_calibration_roads():
    with database() as connection:
        config = load_traffic_config(connection)
    return {'roads': [{'slug': slug, 'name': info[0], 'source': config.roads[slug].source if slug in config.roads
                       else ('jogjakota' if info[3] else 'jogjaprov')} for slug, info in CAMERA_ROUTES.items()],
            'minimum_active_seconds': config.minimum_active_seconds}


@app.get('/api/traffic-calibration/{slug}')
def traffic_calibration(slug: str, source: Literal['jogjakota', 'jogjaprov']):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, 'Ruas tidak ditemukan.')
    with database() as connection:
        road = load_traffic_config(connection).roads.get(slug)
    if not road or road.source != source:
        return {'calibration': None}
    factors = road.current_factors()
    return {'calibration': road.model_copy(update={'factors': factors}),
            'needs_heavy_factor': factors is not None and 'Kendaraan Berat' not in factors}


@app.put('/api/traffic-calibration/{slug}')
async def save_traffic_calibration(slug: str, calibration: Calibration):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, 'Ruas tidak ditemukan.')
    values = calibration.model_dump()
    with database() as connection:
        if not postgres_dsn():
            connection.execute('BEGIN IMMEDIATE')
        config = load_traffic_config(connection, for_update=True)
        road = Road(**values)
        config.roads[slug] = road
        connection.execute('UPDATE traffic_settings SET config=? WHERE id=1', (config.model_dump_json(),))
    worker = getattr(app.state, 'workers', {}).get(slug)
    if worker:
        worker.preview_direction = road.direction if worker.source == road.source else None
    return {'calibration': road}


class CameraDirectionUpdate(BaseModel):
    source: Literal['jogjakota', 'jogjaprov']
    direction: Direction


@app.patch('/api/traffic-calibration/{slug}/direction')
async def save_camera_direction(slug: str, update: CameraDirectionUpdate):
    if slug not in CAMERA_ROUTES:
        raise HTTPException(404, 'Ruas tidak ditemukan.')
    worker = getattr(app.state, 'workers', {}).get(slug)
    if worker and worker.active and worker.source != update.source:
        raise HTTPException(409, 'Sumber kamera berubah. Tunggu tayangan terbaru sebelum menyimpan.')
    with database() as connection:
        if not postgres_dsn():
            connection.execute('BEGIN IMMEDIATE')
        config = load_traffic_config(connection, for_update=True)
        existing = config.roads.get(slug)
        if existing and existing.source != update.source and existing.capacity_smp_hour is not None:
            raise HTTPException(409, 'Parameter DJ tersimpan untuk sumber lain. Ubah sumber melalui Config.')
        road = existing.model_copy(update={'direction': update.direction}) if existing and existing.source == update.source else Road(**update.model_dump())
        config.roads[slug] = road
        connection.execute('UPDATE traffic_settings SET config=? WHERE id=1', (config.model_dump_json(),))
    if worker and worker.source == update.source:
        worker.preview_direction = road.direction
    return {'direction': road.direction}


@app.get("/api/monitoring/sessions")
async def monitoring_sessions(limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)):
    return {"sessions": monitoring_history(limit, offset)}


@app.delete("/api/monitoring/sessions/{batch_id}")
async def delete_monitoring_session(batch_id: str):
    async with app.state.monitoring_lock:
        with database() as connection:
            batch = connection.execute(
                "SELECT status FROM monitoring_batches WHERE batch_id=?", (batch_id,)
            ).fetchone()
            if not batch:
                raise HTTPException(404, "Sesi pemantauan tidak ditemukan")
            if batch["status"] in ("preparing", "recording", "paused"):
                raise HTTPException(409, "Hentikan sesi aktif sebelum menghapusnya")
            connection.execute(
                "DELETE FROM crossings WHERE session_id IN (SELECT id FROM recording_sessions WHERE batch_id=?)",
                (batch_id,),
            )
            connection.execute("DELETE FROM recording_sessions WHERE batch_id=?", (batch_id,))
            connection.execute("DELETE FROM monitoring_pauses WHERE batch_id=?", (batch_id,))
            connection.execute("DELETE FROM monitoring_batches WHERE batch_id=?", (batch_id,))
    return {"deleted": True, "batch_id": batch_id}


@app.get("/api/monitoring/sessions/{batch_id}")
async def monitoring_session(batch_id: str):
    snapshot = monitoring_snapshot(batch_id)
    if not snapshot["batch_id"]:
        raise HTTPException(404, "Sesi pemantauan tidak ditemukan")
    return snapshot


@app.post("/api/monitoring")
async def start_monitoring():
    async with app.state.monitoring_lock:
        if monitoring_snapshot()["active"]:
            raise HTTPException(409, "Sesi pemantauan seluruh kamera sudah berjalan")
        with database() as connection:
            config = load_traffic_config(connection)
            regions = {slug: region for slug, road in config.roads.items() if road.direction in DIRECTIONS
                       and (region := saved_region(connection, slug, road.source))}
        available = [camera for camera in (await cameras())['cameras'] if camera['available']]
        if not available:
            raise HTTPException(409, 'Belum ada CCTV koridor yang tersedia.')
        missing = [camera['name'] for camera in available if camera['slug'] not in regions]
        if missing:
            raise HTTPException(409, 'Perekaman belum dimulai. Atur arah hitung dan area deteksi di Config untuk: ' + ', '.join(missing) + '.')
        candidates = [camera['slug'] for camera in available]
        resolved = await asyncio.gather(*(camera_detail(slug, config.roads[slug].source) for slug in candidates), return_exceptions=True)
        participants = [(slug, detail) for slug, detail in zip(candidates, resolved)
                        if isinstance(detail, dict) and detail['source'] == config.roads[slug].source
                        and (not (worker := app.state.workers.get(slug)) or not worker.active or worker.source == detail['source'])]
        ready = {slug for slug, _ in participants}
        unavailable = [camera['name'] for camera in available if camera['slug'] not in ready]
        if unavailable:
            raise HTTPException(409, 'Perekaman belum dimulai. Periksa sumber CCTV untuk: ' + ', '.join(unavailable) + '.')
        batch_id = str(uuid4())
        locations = {slug: coordinates for slug, detail in participants
                     if (coordinates := camera_coordinates(detail.get('lat'), detail.get('lng'))) is not None}
        create_monitoring_batch(batch_id, config, locations)
        sessions = {
            slug: start_recording_row(slug, detail['source'], batch_id, status='preparing', direction=config.roads[slug].direction, region=regions[slug])
            for slug, detail in participants
        }
        try:
            workers = await asyncio.gather(*(
                get_worker(slug, detail, recording_id=sessions[slug], direction=config.roads[slug].direction, region=regions[slug])
                for slug, detail in participants
            ))
        except Exception:
            stop_monitoring_batch(batch_id, "interrupted")
            for slug, recording_id in sessions.items():
                worker = app.state.workers.get(slug)
                if worker and worker.recording_id == recording_id:
                    worker.recording_id = None
            raise
        for (slug, _), worker in zip(participants, workers):
            update_recording_source(sessions[slug], worker.source)
        app.state.monitoring_watchdogs[batch_id] = asyncio.create_task(watch_monitoring_batch(batch_id))
        return monitoring_snapshot(batch_id)


@app.delete("/api/monitoring")
async def stop_monitoring():
    async with app.state.monitoring_lock:
        snapshot = monitoring_snapshot()
        if not snapshot["batch_id"] or not snapshot["active"]:
            raise HTTPException(409, "Tidak ada sesi pemantauan aktif")
        with database() as connection:
            sessions = [dict(row) for row in connection.execute(
                "SELECT id,slug FROM recording_sessions WHERE batch_id=?",
                (snapshot["batch_id"],),
            )]
        stop_monitoring_batch(snapshot["batch_id"])
        watchdog = app.state.monitoring_watchdogs.pop(snapshot["batch_id"], None)
        if watchdog and not watchdog.done():
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
        for session in sessions:
            worker = app.state.workers.get(session["slug"])
            if worker and worker.recording_id == session["id"]:
                worker.recording_id = None
                worker.batch_ready = False
        return monitoring_snapshot(snapshot["batch_id"])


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


def rewrite_playlist(text: str, slug: str, playlist_url: str, source: Optional[str] = None) -> str:
    prefix = f"/api/streams/{quote(slug, safe='')}/"

    def local_url(uri: str) -> str:
        target = urlsplit(urljoin(playlist_url, uri))
        source_url = urlsplit(playlist_url)
        if target.hostname != source_url.hostname or not target.path.startswith(source_url.path.rsplit("/", 1)[0] + "/"):
            raise HTTPException(502, "Playlist berisi resource di luar direktori stream")
        relative = target.path[len(source_url.path.rsplit("/", 1)[0]) + 1:]
        query = target.query
        if source:
            query += ("&" if query else "") + "source=" + source
        return prefix + quote(relative, safe="/._-") + (("?" + query) if query else "")

    text = re.sub(r'URI="([^"]+)"', lambda m: f'URI="{local_url(m.group(1))}"', text)
    return "\n".join(local_url(line.strip()) if line.strip() and not line.lstrip().startswith("#") else line for line in text.splitlines())


@app.get("/api/streams/{slug}/{resource:path}")
async def stream(
    slug: str,
    resource: str,
    source: Optional[Literal["jogjaprov", "jogjakota"]] = None,
):
    detail = await camera_detail(slug, source)
    target = proxy_target(detail["stream_url"], resource)
    client: httpx.AsyncClient = app.state.client

    async def open_upstream(url: str, camera_detail: dict):
        headers = {}
        if camera_detail["source"] == "jogjakota":
            headers = {
                "Origin": SECONDARY_BASE_URL,
                "Referer": f"{SECONDARY_BASE_URL}/",
            }
        try:
            upstream_response = await client.send(client.build_request("GET", url, headers=headers), stream=True)
            upstream_response.raise_for_status()
            return upstream_response
        except httpx.HTTPStatusError as exc:
            await exc.response.aclose()
            raise HTTPException(exc.response.status_code, "Sumber stream menolak permintaan") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Sumber stream tidak dapat dihubungi") from exc

    try:
        upstream = await open_upstream(target, detail)
    except HTTPException:
        if detail.get("fallback"):
            raise
        detail = await fallback_camera_detail(slug)
        app.state.details[slug] = (monotonic() + 300, detail)
        target = proxy_target(detail["stream_url"], resource)
        upstream = await open_upstream(target, detail)

    content_type = upstream.headers.get("content-type", "application/octet-stream")
    if resource.endswith(".m3u8") or "mpegurl" in content_type:
        body = await upstream.aread()
        await upstream.aclose()
        try:
            playlist = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(502, "Playlist tidak valid") from exc
        return Response(
            rewrite_playlist(playlist, slug, target, detail["source"]),
            media_type="application/vnd.apple.mpegurl",
            headers={"Cache-Control": "no-store", "X-CCTV-Source": detail["source"]},
        )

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
