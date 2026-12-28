import asyncio
import os
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from backend import main, system_resources
from backend.main import CAMERA_ROUTES, IouTracker, enters_region, fallback_cameras_from_catalog, proxy_target, rewrite_playlist
from fastapi.testclient import TestClient


@patch.dict(os.environ, {"TRAFFIC_INFERENCE_DEVICE": "auto"})
def check_inference_providers():
    cpu, cuda = "CPUExecutionProvider", "CUDAExecutionProvider"
    coreml = "CoreMLExecutionProvider"
    coreml_options = [(coreml, {"MLComputeUnits": "CPUAndGPU"}), cpu]
    model = str(main.MODEL_PATH)
    with patch.object(main.ort, "get_available_providers", return_value=[cpu]), \
            patch.object(main.ort, "InferenceSession") as create:
        assert main.create_inference_session() is create.return_value
        create.assert_called_once_with(model, providers=[cpu])

    with patch.object(main.ort, "get_available_providers", return_value=[cuda, cpu]), \
            patch.object(main.ort, "preload_dlls", create=True) as preload, \
            patch.object(main.ort, "InferenceSession") as create, \
            patch.object(main.logger, "warning") as warn:
        create.return_value.get_providers.return_value = [cuda, cpu]
        assert main.create_inference_session() is create.return_value
        preload.assert_called_once_with(directory="")
        create.assert_called_once_with(model, providers=[cuda, cpu])
        warn.assert_not_called()

        create.reset_mock()
        create.return_value.get_providers.return_value = [cpu]
        assert main.create_inference_session() is create.return_value
        create.assert_called_once_with(model, providers=[cuda, cpu])
        warn.assert_called_once()

        create.reset_mock()
        fallback = Mock()
        create.side_effect = [RuntimeError("CUDA unavailable"), fallback]
        assert main.create_inference_session() is fallback
        assert [call.kwargs["providers"] for call in create.call_args_list] == [[cuda, cpu], [cpu]]

    with patch.dict(os.environ, {"TRAFFIC_INFERENCE_DEVICE": "cpu"}), \
            patch.object(main.ort, "get_available_providers") as available, \
            patch.object(main.ort, "InferenceSession") as create:
        assert main.create_inference_session() is create.return_value
        available.assert_not_called()
        create.assert_called_once_with(model, providers=[cpu])

    with patch.dict(os.environ, {"TRAFFIC_INFERENCE_DEVICE": "cuda"}), \
            patch.object(main.ort, "get_available_providers", return_value=[cpu]), \
            patch.object(main.ort, "InferenceSession") as create, \
            patch.object(main.logger, "warning") as warn:
        assert main.create_inference_session() is create.return_value
        create.assert_called_once_with(model, providers=[cpu])
        warn.assert_called_once()

    with patch.object(main.sys, "platform", "darwin"), \
            patch.object(main.ort, "get_available_providers", return_value=[coreml, cpu]), \
            patch.object(main.ort, "InferenceSession") as create:
        create.return_value.get_providers.return_value = [coreml, cpu]
        assert main.create_inference_session() is create.return_value
        create.assert_called_once_with(model, providers=coreml_options)

    with patch.dict(os.environ, {"TRAFFIC_INFERENCE_DEVICE": "coreml"}), \
            patch.object(main.ort, "get_available_providers", return_value=[coreml, cpu]), \
            patch.object(main.ort, "InferenceSession") as create, \
            patch.object(main.logger, "warning") as warn:
        fallback = Mock()
        create.side_effect = [RuntimeError("Core ML unavailable"), fallback]
        assert main.create_inference_session() is fallback
        assert [call.kwargs["providers"] for call in create.call_args_list] == [coreml_options, [cpu]]
        warn.assert_called_once()

    with patch.object(main.sys, "platform", "linux"), \
            patch.object(main.ort, "get_available_providers", return_value=[coreml, cpu]), \
            patch.object(main.ort, "InferenceSession") as create:
        assert main.create_inference_session() is create.return_value
        create.assert_called_once_with(model, providers=[cpu])


def check_system_resources():
    nvml = system_resources.pynvml
    with patch.object(nvml, "nvmlInit", side_effect=nvml.NVMLError_LibraryNotFound):
        assert system_resources.SystemResources().gpu_percent() is None

    with patch.object(nvml, "nvmlInit"), patch.object(nvml, "nvmlShutdown") as shutdown, \
            patch.object(nvml, "nvmlDeviceGetCount", return_value=2), \
            patch.object(nvml, "nvmlDeviceGetHandleByIndex", side_effect=[0, 1]), \
            patch.object(nvml, "nvmlDeviceGetUtilizationRates", side_effect=[Mock(gpu=0), Mock(gpu=27)]), \
            patch.object(system_resources.psutil, "cpu_percent", return_value=45) as cpu, \
            patch.object(system_resources.psutil, "virtual_memory", return_value=Mock(percent=62)):
        monitor = system_resources.SystemResources()
        model = Mock()
        try:
            with patch.object(main, "postgres_dsn", return_value=None) as dsn, \
                    patch.dict(os.environ, {"TRAFFIC_DATABASE_LOCATION": ""}), \
                    patch.object(main.app.state, "system_resources", monitor, create=True), \
                    patch.object(main.app.state, "model", model, create=True):
                client = TestClient(main.app)
                try:
                    model.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    response = client.get("/api/system/resources")
                    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
                    assert response.json() == {
                        "cpu_percent": 45, "ram_percent": 62, "gpu_percent": 27,
                        "inference_mode": "gpu", "inference_provider": "CUDAExecutionProvider",
                        "database_location": "local",
                    }
                    model.get_providers.return_value = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
                    payload = client.get("/api/system/resources").json()
                    assert payload["inference_mode"] == "gpu" and payload["inference_provider"] == "CoreMLExecutionProvider"
                    model.get_providers.return_value = ["CPUExecutionProvider"]
                    dsn.return_value = "postgresql://db.example.test/traffic"
                    payload = client.get("/api/system/resources").json()
                    assert payload["inference_mode"] == "cpu" and payload["database_location"] == "cloud"
                    dsn.return_value = "postgresql://127.0.0.1:55432/traffic"
                    assert client.get("/api/system/resources").json()["database_location"] == "local"
                    cpu.assert_called_once_with(interval=0.1)
                finally:
                    client.close()
        finally:
            monitor.close()
        shutdown.assert_called_once()


def check_detector():
    model = Mock()
    model.get_inputs.return_value = [Mock(shape=[1, 3, 960, 960])]
    model.get_inputs.return_value[0].name = 'images'
    model.get_outputs.return_value = [Mock(shape=[1, 7, 18900])]
    model.get_modelmeta.return_value.custom_metadata_map = {
        'names': "{0: 'Sepeda Motor', 1: 'Mobil', 2: 'Kendaraan Berat'}"
    }
    output = main.np.zeros((1, 7, 18900), dtype=main.np.float32)
    for i in range(3):
        output[0, :4, i] = [480, 480, 240, 120]
        output[0, 4+i, i] = .95 - i * .1
    output[0, :, 3] = output[0, :, 0]
    model.run.return_value = [output]
    with patch.multiple(main.app.state, create=True, model=model, model_input=main.validate_detector(model),
                        inference_lock=threading.Lock()):
        result = main.detect_frame(main.np.zeros((720, 1280, 3), dtype=main.np.uint8), .25, 'test')
    assert model.run.call_args.args[1]['images'].shape == (1, 3, 960, 960)
    assert result['counts'] == {'Sepeda Motor': 1, 'Mobil': 1, 'Kendaraan Berat': 1}
    assert [d['class_name'] for d in result['detections']] == ['Sepeda Motor', 'Mobil', 'Kendaraan Berat']
    assert all(d['bbox_xyxy'] == [480, 280, 800, 440] for d in result['detections'])


@patch.object(main, "postgres_dsn", return_value=None)
def check_traffic_analysis(_postgres_dsn):
    settings = {'source': 'jogjakota', 'direction': 'kiri_ke_kanan', 'roi': main.DEFAULT_REGION['points'],
                'capacity_smp_hour': 20, 'factors': dict.fromkeys(main.CLASS_NAMES, 1), 'reference': 'Simulasi uji'}
    old = {'Sepeda Motor': 1, 'Mobil Penumpang': 1, 'Bus': 2, 'Truck': 2}
    seed = main.TrafficConfig.model_validate({'roads': {
        'jalan-tugu': {**settings, 'origin': 'A', 'destination': 'C', 'factors': old},
        'jalan-juadi': {**settings, 'factors': {**old, 'Truck': 3}},
        'jalan-magelang': {**settings, 'origin': 'A', 'destination': 'B'},
        'jalan-affandi': {**settings, 'origin': 'B', 'destination': 'C'},
        'jalan-bantul': settings,
    }})
    with tempfile.TemporaryDirectory() as directory, patch.object(main, 'DB_PATH', Path(directory) / 'test.sqlite3'), patch.object(main.app.state, 'workers', {}, create=True):
        path = Path(directory) / 'legacy.json'
        path.write_text(seed.model_dump_json(), encoding='utf-8')
        with patch.dict(main.os.environ, {'TRAFFIC_ANALYSIS_CONFIG': str(path)}):
            main.initialize_database()
        client = TestClient(main.app)
        calibration_url = '/api/traffic-calibration/jalan-tugu'
        query_url = calibration_url + '?source=jogjakota'
        original = client.get(query_url).json()['calibration']
        assert original['capacity_smp_hour'] == '20'
        assert original['factors'] == {'Sepeda Motor': '1', 'Mobil': '1', 'Kendaraan Berat': '2'}
        conflict = client.get('/api/traffic-calibration/jalan-juadi?source=jogjakota').json()
        assert conflict['needs_heavy_factor'] and 'Kendaraan Berat' not in conflict['calibration']['factors']
        snapshot = main.TrafficConfig.model_validate_json(seed.session_snapshot())
        assert snapshot.roads['jalan-juadi'].capacity_smp_hour is None
        assert snapshot.roads['jalan-tugu'].factors['Kendaraan Berat'] == 2
        assert seed.roads['jalan-juadi'].factors['Truck'] == 3
        updated = {**{key: value for key, value in settings.items() if key != 'roi'}, 'origin': 'A', 'destination': 'C', 'capacity_smp_hour': 40}
        assert client.put('/api/cameras/jalan-tugu/region?source=jogjakota', json=main.DEFAULT_REGION).status_code == 200
        assert client.get('/api/cameras/jalan-tugu/stats?source=jogjakota').json()['region'] == main.DEFAULT_REGION
        with patch.object(main.app.state, 'monitoring_lock', asyncio.Lock(), create=True), patch.object(main, 'cameras', new=AsyncMock(return_value={'cameras': [
            {'slug': 'jalan-tugu', 'name': 'Jalan Tugu', 'available': True},
            {'slug': 'jalan-magelang', 'name': 'Jalan Magelang', 'available': True},
        ]})), patch.object(main, 'camera_detail', new=AsyncMock()) as resolve_camera:
            before = main.monitoring_snapshot()['batch_id']
            blocked = client.post('/api/monitoring')
            assert blocked.status_code == 409 and 'Jalan Magelang' in blocked.json()['detail']
            assert main.monitoring_snapshot()['batch_id'] == before
            resolve_camera.assert_not_awaited()
        main.create_monitoring_batch('test', locations={
            'jalan-tugu': (-7.8, 110.3), 'jalan-magelang': (-7.799, 110.3), 'jalan-affandi': (-7.798, 110.3),
            'jalan-bantul': (-7.7999, 110.3),
        })
        assert client.put('/api/traffic-calibration/jalan-bantul', json={'source': 'jogjakota', 'direction': 'ke_kanan_bawah'}).status_code == 422
        assert main.Road(source='jogjakota', direction='ke_kanan_bawah').direction == 'ke_kanan_bawah'
        assert client.put(calibration_url, json={**updated, 'capacity_smp_hour': -1}).status_code == 422
        assert client.put(calibration_url, json=updated).status_code == 200
        assert client.patch(calibration_url + '/direction', json={'source': 'jogjakota', 'direction': 'bawah_ke_atas'}).json()['direction'] == 'bawah_ke_atas'
        revised = client.get(query_url).json()['calibration']
        assert revised['direction'] == 'bawah_ke_atas' and revised['capacity_smp_hour'] == '40'
        assert revised['reference'] == settings['reference'] and revised['factors']['Kendaraan Berat'] == '1'
        assert client.patch(calibration_url + '/direction', json={'source': 'jogjaprov', 'direction': 'bawah_ke_atas'}).status_code == 409
        with patch.dict(main.os.environ, {'TRAFFIC_ANALYSIS_CONFIG': str(path)}):
            main.initialize_database()
        assert client.get(query_url).json()['calibration']['capacity_smp_hour'] == '40'
        main.create_monitoring_batch('next')
        with main.database() as db:
            frozen = db.execute("SELECT analysis_config FROM monitoring_batches WHERE batch_id='next'").fetchone()[0]
        assert main.TrafficConfig.model_validate_json(frozen).roads['jalan-tugu'].capacity_smp_hour == 40
        for slug, count in [('jalan-tugu', 18), ('jalan-magelang', 17), ('jalan-bantul', 2), ('jalan-affandi', 1)]:
            session = main.start_recording_row(slug, 'jogjakota', 'test', direction='kiri_ke_kanan', region=main.DEFAULT_REGION)
            main.update_recording_source(session, 'jogjakota')
            for track_id in range(count):
                main.save_crossing(session, track_id, 'Mobil', 'kiri_ke_kanan')
            main.save_crossing(session, 99, 'Mobil', 'kanan_ke_kiri')
        endpoint = '/api/monitoring/sessions/test/analysis'
        assert client.get('/api/monitoring/sessions/missing/analysis').status_code == 404
        now = datetime.now(timezone.utc)
        with main.database() as db:
            db.execute('UPDATE monitoring_batches SET started_at=?,stopped_at=?,status=? WHERE batch_id=?',
                       ((now - timedelta(hours=1)).isoformat(), now.isoformat(), 'stopped', 'test'))
        response = client.get(endpoint)
        assert response.status_code == 200
        roads = {row['slug']: row for row in response.json()['roads']}
        assert roads['jalan-tugu']['potential_congestion'] is True
        assert roads['jalan-tugu']['dj'] == 0.9
        assert roads['jalan-magelang']['potential_congestion'] is False
        assert roads['jalan-tugu']['counts']['Mobil'] == 18
        assert roads['jalan-tugu']['nearby_alternative'] == {
            'road_slug': 'jalan-magelang', 'road_name': 'Jalan Magelang', 'dj': 0.85, 'distance_m': 111,
        }
        main.update_recording_source(session, 'jogjaprov')
        roads = {row['slug']: row for row in client.get(endpoint).json()['roads']}
        assert roads['jalan-affandi']['status'] == 'calibration_mismatch'
        assert roads['jalan-tugu']['nearby_alternative']['road_slug'] == 'jalan-magelang'
        with main.database() as db:
            bantul_id = db.execute("SELECT id FROM recording_sessions WHERE batch_id='test' AND slug='jalan-bantul'").fetchone()[0]
        for track_id in range(2, 18):
            main.save_crossing(bantul_id, track_id, 'Mobil', 'kiri_ke_kanan')
        bantul = next(row for row in client.get(endpoint).json()['roads'] if row['slug'] == 'jalan-bantul')
        assert bantul['potential_congestion'] and bantul['nearby_alternative'] is None
        with main.database() as db:
            db.execute("UPDATE monitoring_batches SET camera_locations=NULL WHERE batch_id='test'")
        assert next(row for row in client.get(endpoint).json()['roads'] if row['slug'] == 'jalan-tugu')['nearby_alternative'] is None
        with main.database() as db:
            db.execute("UPDATE monitoring_batches SET count_method='area' WHERE batch_id='test'")
            db.execute("UPDATE recording_sessions SET analysis_roi=? WHERE batch_id='test' AND slug='jalan-tugu'",
                       (main.json.dumps(settings['roi']),))
        assert main.monitoring_snapshot('test')['count_method'] == 'area'
        assert next(row for row in client.get(endpoint).json()['roads'] if row['slug'] == 'jalan-tugu')['dj'] == 0.9

        main.create_monitoring_batch('historical')
        legacy = main.start_recording_row('jalan-juadi', 'jogjakota', 'historical', direction='kiri_ke_kanan', region=main.DEFAULT_REGION)
        for i, name in enumerate(['Bus', 'Truck', 'Mobil Penumpang']):
            main.save_crossing(legacy, i, name, 'kiri_ke_kanan')
        with main.database() as db:
            db.execute("UPDATE monitoring_batches SET analysis_config=?, started_at=?, stopped_at=?, status='stopped' WHERE batch_id='historical'",
                       (seed.model_dump_json(), (now - timedelta(hours=1)).isoformat(), now.isoformat()))
        assert main.recording_snapshot('jalan-juadi')['total_vehicles'] == 3
        historical = next(s for s in main.monitoring_history() if s['batch_id'] == 'historical')
        assert historical['crossed_counts'] == {'Sepeda Motor': 0, 'Mobil': 1, 'Kendaraan Berat': 2}
        assert main.monitoring_analysis('historical')['roads'][0]['smp_hour'] == 6


@patch.object(main, "postgres_dsn", return_value=None)
def demo(_postgres_dsn):
    check_traffic_analysis()
    assert len(CAMERA_ROUTES) == 18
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
    fallback = fallback_cameras_from_catalog([
        {"cctv_title": "Selatan Tugu", "cctv_id": "431", "cctv_status": "0", "cctv_link": "https://cctvjss.jogjakota.go.id/margo-utomo/Toko-Cat-Wahyu.stream/playlist.m3u8",
         "cctv_latitude": "-7.8", "cctv_longitude": "110.3"}
    ])
    assert [c['slug'] for c in fallback] == list(CAMERA_ROUTES)
    assert [c['name'] for c in fallback if c['available']] == ['Jalan Tugu']
    assert fallback[1]['lat'] == -7.8 and fallback[1]['road_type'] == '4/2-T'
    tracker = IouTracker()
    detection = {"class_id": 0, "class_name": "Sepeda Motor", "confidence": 0.9, "bbox_xyxy": [10, 10, 30, 30]}
    track_id = tracker.update([detection])[0]["track_id"]
    assert tracker.update([{**detection, "bbox_xyxy": [11, 10, 31, 30]}])[0]["track_id"] == track_id
    assert tracker.update([{**detection, "class_id": 1, "class_name": "Mobil"}])[0]["track_id"] != track_id
    path = [(0.10, .3), (0.11, .3), (0.12, .3), (0.13, .3)]
    assert main.moves_in_direction(path, 'kiri_ke_kanan')
    assert main.moves_in_direction(path[::-1], 'kanan_ke_kiri')
    assert not main.moves_in_direction(path[::-1], 'kiri_ke_kanan')
    downward = [(0.5 + i * .002, 0.5 + i * .012) for i in range(5)]
    assert main.moves_in_direction(downward, 'atas_ke_bawah', 16 / 9)
    assert not main.moves_in_direction(downward, 'kiri_ke_kanan', 16 / 9)
    assert not main.moves_in_direction([(.10, .3), (.11, .3), (.10, .3), (.11, .3)], 'kiri_ke_kanan')
    assert not main.moves_in_direction([(.10, .3), (.12, .3), (.14, .3), (.14, .34)], 'kiri_ke_kanan')
    region = main.rectangle_region(.25, .25, .5, .5)
    assert not enters_region(None, (0.5, 0.5), region)
    assert enters_region((0.1, 0.5), (0.3, 0.5), region)
    assert not enters_region((0.3, 0.5), (0.5, 0.5), region)
    assert not enters_region((0.1, 0.1), (0.2, 0.2), region)
    concave = {'points': [{'x': x, 'y': y} for x, y in [(0, 0), (1, 0), (1, .25), (.25, .25), (.25, 1), (0, 1)]]}
    main.validate_polygon(concave)
    assert not main.inside_region((.5, .5), concave)
    assert enters_region((.5, .5), (.25, .5), concave)
    crossed = {'points': [region['points'][i] for i in (0, 2, 1, 3)]}
    try:
        main.validate_polygon(crossed)
    except main.HTTPException as exc:
        assert exc.status_code == 422
    else:
        raise AssertionError('crossed edges must be rejected')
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
                return {"detections": [detection, {**detection, "bbox_xyxy": [200, 60, 240, 90]},
                                      {**detection, "bbox_xyxy": [200, 220, 240, 300]}]}
            cap = Mock()
            cap.get.return_value = 25.0
            with patch.object(main, 'open_capture', return_value=cap), patch.object(main, 'read_frame', return_value=frame), patch.object(main, 'detect_frame', side_effect=detect_once):
                asyncio.run(worker.run())
            assert worker.frame_version == 1 and worker.status == "idle"
            assert sum(worker.counts.values()) == 0 and worker.visible_direction is None
            worker.preview_direction = 'kiri_ke_kanan'
            worker.preview_region = main.rectangle_region(0, 0, .4, .4)
            for step in range(6):
                matching = worker.update_tracks([
                    {**detection, 'track_id': ident, 'bbox_xyxy': [x, y, x + 40, y + 30]}
                    for ident, x, y in [(1, 10 + step * 4, 10 + step * 5), (2, 120 - step * 4, 10),
                                        (3, 180 + step % 2, 10), (4, 300 + step * 4, 10)]
                ], 640, 360)
            assert [item['track_id'] for item in matching] == [1]
            assert worker.counts['Sepeda Motor'] == 1 and worker.visible_direction == 'kiri_ke_kanan'
            session = main.start_recording_row('sample-cam', 'jogjakota', direction='kiri_ke_kanan')
            worker.recording_id = session
            worker.count_direction = 'kiri_ke_kanan'
            worker.recording_region = worker.preview_region

            def trajectories():
                for step in range(8):
                    yield {'detections': [
                        {**detection, 'bbox_xyxy': [x, y, x + 40, y + 30]}
                        for x, y in [(10 + step * 7, 10 + step * 8), (120 - step * 7, 90), (300 + step % 2, 95)]
                    ]}
                worker.recording_id = None
                yield {'detections': []}

            with patch.object(main, 'open_capture', return_value=cap), patch.object(main, 'read_frame', return_value=frame), patch.object(main, 'read_sample', return_value=frame), patch.object(main, 'detect_frame', side_effect=trajectories()):
                asyncio.run(worker.run())
            assert main.recording_snapshot('sample-cam')['total_vehicles'] == 1
            with main.database() as connection:
                connection.execute('INSERT INTO camera_regions(slug,source,x,y,width,height) VALUES(?,?,?,?,?,?)',
                                   ('sample-cam', 'jogjaprov', .25, .25, .5, .5))
            assert main.get_region("sample-cam", "jogjaprov") == region
            main.save_region("sample-cam", "jogjaprov", concave)
            assert main.get_region("sample-cam", "jogjaprov") == concave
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
            main.save_crossing(second, 2, "Kendaraan Berat", "kiri_ke_kanan")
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
            thumbnail_frame = main.np.zeros((1080, 1920, 3), dtype=main.np.uint8)
            async def thumbnail_checks():
                with patch.object(main, 'camera_detail', new=AsyncMock(return_value={
                    "source": "jogjaprov",
                    "stream_url": "https://cctv.jogjaprov.go.id/cctv-proxy/sample.m3u8",
                })), patch.object(main, 'capture_frame', return_value=thumbnail_frame) as capture:
                    first = await main.camera_snapshot("jalan-tugu")
                    second = await main.camera_snapshot("jalan-tugu")
                    assert first.media_type == "image/jpeg" and first.body.startswith(b"\xff\xd8")
                    thumbnail = main.cv2.imdecode(main.np.frombuffer(first.body, dtype=main.np.uint8), main.cv2.IMREAD_COLOR)
                    assert thumbnail.shape == (540, 960, 3)
                    assert second.body == first.body and capture.call_count == 1
            asyncio.run(thumbnail_checks())
    finally:
        main.DB_PATH = original_db


if __name__ == "__main__":
    check_detector()
    check_inference_providers()
    check_system_resources()
    demo()
    print("Backend checks passed")
