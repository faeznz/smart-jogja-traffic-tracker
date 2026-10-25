import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import main
from main import CAMERA_ROUTES, FALLBACK_CAMERA_TITLES, IouTracker, enters_region, fallback_cameras_from_catalog, proxy_target, rewrite_playlist


def demo():
    assert len(CAMERA_ROUTES) == 6
    assert CAMERA_ROUTES["simpang-monjali-view-selatan"] == ("Utara", "Selatan")
    stream = "https://cctv.jogjaprov.go.id/cctv-proxy/atcs-kota/streams/cam.stream.m3u8"
    assert proxy_target(stream, "cam.stream0001.ts").endswith("/cam.stream0001.ts")
    playlist = "#EXTM3U\n#EXTINF:2,\ncam.stream0001.ts\n"
    rewritten = rewrite_playlist(playlist, "sample-cam", stream)
    assert "/api/streams/sample-cam/cam.stream0001.ts" in rewritten
    fallback = rewrite_playlist(playlist, "sample-cam", stream, "jogjakota")
    assert "source=jogjakota" in fallback
    try:
        proxy_target(stream, "../outside.ts")
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 400
    else:
        raise AssertionError("path traversal must be rejected")
    assert len(FALLBACK_CAMERA_TITLES) == len(CAMERA_ROUTES)
    fallback = fallback_cameras_from_catalog([
        {"cctv_title": title, "cctv_id": str(i), "cctv_status": "0",
         "cctv_latitude": "-7.8", "cctv_longitude": "110.3"}
        for i, title in enumerate(FALLBACK_CAMERA_TITLES.values())
    ])
    assert len(fallback) == 6
    assert all(camera["source"] == "jogjakota" and camera["lat"] == -7.8 for camera in fallback)
    tracker = IouTracker()
    detection = {"class_id": 3, "class_name": "Sepeda Motor", "confidence": 0.9, "bbox_xyxy": [10, 10, 30, 30]}
    track_id = tracker.update([detection])[0]["track_id"]
    assert tracker.update([{**detection, "bbox_xyxy": [11, 10, 31, 30]}])[0]["track_id"] == track_id
    assert tracker.update([{**detection, "class_id": 0}])[0]["track_id"] != track_id
    region = {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5}
    assert not enters_region(None, (0.5, 0.5), region)
    assert enters_region((0.1, 0.5), (0.3, 0.5), region)
    assert not enters_region((0.3, 0.5), (0.5, 0.5), region)
    assert not enters_region((0.1, 0.1), (0.2, 0.2), region)
    original_db = main.DB_PATH
    try:
        with tempfile.TemporaryDirectory() as directory:
            main.DB_PATH = Path(directory) / "traffic.sqlite3"
            main.initialize_database()
            worker = main.CameraWorker("sample-cam", {
                "source": "jogjakota",
                "stream_url": "https://cctvjss.jogjakota.go.id/atcs/sample/playlist.m3u8",
            })
            worker.viewers = 1
            frame = main.np.zeros((360, 640, 3), dtype=main.np.uint8)
            def detect_once(*_args):
                worker.viewers = 0
                return {"detections": [], "counts": {name: 0 for name in main.CLASS_NAMES}}
            with patch("main.open_capture", return_value=Mock()), patch("main.read_frame", return_value=frame), patch("main.detect_frame", side_effect=detect_once):
                asyncio.run(worker.run())
            assert worker.frame_version == 1 and worker.status == "idle"
            main.save_region("sample-cam", "jogjaprov", region)
            assert main.get_region("sample-cam", "jogjaprov") == region
            assert main.get_region("sample-cam", "jogjakota") == main.DEFAULT_REGION
            session = main.start_recording_row("sample-cam", "jogjaprov")
            assert main.save_crossing(session, 1, "Sepeda Motor", "atas_ke_bawah")
            assert not main.save_crossing(session, 1, "Sepeda Motor", "atas_ke_bawah")
            assert main.recording_snapshot("sample-cam")["total_vehicles"] == 1
            main.stop_recording_row(session)
            assert main.recording_snapshot("sample-cam")["status"] == "stopped"
            session = main.start_recording_row("sample-cam", "jogjaprov")
            worker = main.CameraWorker("sample-cam", {"source": "jogjaprov", "stream_url": "https://cctv.jogjaprov.go.id/cctv-proxy/sample.m3u8"})
            worker.recording_id = session
            worker.change_source({"source": "jogjakota", "stream_url": "https://cctvjss.jogjakota.go.id/atcs/sample/playlist.m3u8"})
            assert worker.recording_id is None
            assert main.recording_snapshot("sample-cam")["status"] == "source_changed"
            main.app.state.workers = {}
            batch = "test-batch"
            main.create_monitoring_batch(batch)
            first = main.start_recording_row("camera-one", "jogjaprov", batch, status="preparing")
            second = main.start_recording_row("camera-two", "jogjakota", batch, status="preparing")
            workers = {}
            for slug, recording_id, source in (("camera-one", first, "jogjaprov"), ("camera-two", second, "jogjakota")):
                worker = main.CameraWorker(slug, {"source": source, "stream_url": "https://example.test/live.m3u8"})
                worker.recording_id = recording_id
                worker.status = "live"
                worker.last_frame_at = main.monotonic()
                workers[slug] = worker
            main.app.state.workers = workers
            main.set_monitoring_camera_status(first, "ready")
            assert main.monitoring_snapshot(batch)["status"] == "preparing"
            assert main.monitoring_snapshot(batch)["started_at"] is None
            main.set_monitoring_camera_status(second, "ready")
            assert main.monitoring_snapshot(batch)["status"] == "recording"
            assert main.batch_is_counting(first) and main.batch_is_counting(second)
            main.save_crossing(first, 1, "Sepeda Motor", "atas_ke_bawah")
            main.save_crossing(second, 2, "Bus", "kiri_ke_kanan")
            snapshot = main.monitoring_snapshot()
            assert snapshot["active"] and snapshot["batch_id"] == batch
            assert len(snapshot["cameras"]) == 2
            assert sum(camera["total_vehicles"] for camera in snapshot["cameras"]) == 2
            main.set_monitoring_camera_status(first, "error")
            assert main.monitoring_snapshot(batch)["status"] == "paused"
            assert not main.batch_is_counting(first) and not main.batch_is_counting(second)
            workers["camera-one"].last_frame_at = main.monotonic() - main.MONITORING_FRAME_FRESHNESS - 1
            main.set_monitoring_camera_status(first, "ready")
            assert main.monitoring_snapshot(batch)["status"] == "paused"
            workers["camera-one"].last_frame_at = main.monotonic()
            main.set_monitoring_camera_status(first, "ready")
            assert main.monitoring_snapshot(batch)["status"] == "recording"
            assert main.batch_is_counting(first) and main.batch_is_counting(second)
            main.app.state.monitoring_lock = asyncio.Lock()
            try:
                asyncio.run(main.delete_monitoring_session(batch))
            except main.HTTPException as exc:
                assert exc.status_code == 409
            else:
                raise AssertionError("active monitoring sessions must not be deletable")
            history = main.monitoring_history(10)
            assert history[0]["batch_id"] == batch and history[0]["active"]
            assert main.monitoring_snapshot(batch)["batch_id"] == batch
            main.stop_monitoring_batch(batch)
            completed = main.monitoring_snapshot(batch)
            assert not completed["active"] and completed["status"] == "stopped" and completed["stopped_at"]
            assert main.monitoring_history(10)[0]["status"] == "stopped"
            assert main.monitoring_history(1, 1) == []
            assert asyncio.run(main.delete_monitoring_session(batch)) == {"deleted": True, "batch_id": batch}
            assert main.monitoring_snapshot(batch)["batch_id"] is None
            with main.database() as connection:
                assert connection.execute("SELECT COUNT(*) FROM recording_sessions WHERE batch_id=?", (batch,)).fetchone()[0] == 0
                assert connection.execute("SELECT COUNT(*) FROM crossings WHERE session_id IN (?,?)", (first, second)).fetchone()[0] == 0
            main.app.state.workers = {}
            main.app.state.snapshots = {}
            main.app.state.snapshot_locks = {}
            thumbnail_frame = main.np.zeros((180, 320, 3), dtype=main.np.uint8)
            async def thumbnail_checks():
                with patch("main.camera_detail", new=AsyncMock(return_value={
                    "source": "jogjaprov",
                    "stream_url": "https://cctv.jogjaprov.go.id/cctv-proxy/sample.m3u8",
                })), patch("main.capture_frame", return_value=thumbnail_frame) as capture:
                    first = await main.camera_snapshot("simpang-monjali-view-selatan")
                    second = await main.camera_snapshot("simpang-monjali-view-selatan")
                    assert first.media_type == "image/jpeg" and first.body.startswith(b"\xff\xd8")
                    assert second.body == first.body and capture.call_count == 1
            asyncio.run(thumbnail_checks())
    finally:
        main.DB_PATH = original_db


if __name__ == "__main__":
    demo()
    print("Backend checks passed")
