from main import CAMERA_ROUTES, proxy_target, rewrite_playlist


def demo():
    assert len(CAMERA_ROUTES) == 6
    assert CAMERA_ROUTES["simpang-monjali-view-selatan"] == ("Utara", "Selatan")
    stream = "https://cctv.jogjaprov.go.id/cctv-proxy/atcs-kota/streams/cam.stream.m3u8"
    assert proxy_target(stream, "cam.stream0001.ts").endswith("/cam.stream0001.ts")
    playlist = "#EXTM3U\n#EXTINF:2,\ncam.stream0001.ts\n"
    rewritten = rewrite_playlist(playlist, "sample-cam", stream)
    assert "/api/streams/sample-cam/cam.stream0001.ts" in rewritten
    try:
        proxy_target(stream, "../outside.ts")
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 400
    else:
        raise AssertionError("path traversal must be rejected")


if __name__ == "__main__":
    demo()
    print("HLS relay checks passed")
