import asyncio
import io
import sys
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import main  # noqa: E402
import vision  # noqa: E402
from evaluate import score  # noqa: E402
from segment import segment  # noqa: E402

client = TestClient(main.app)


def picture(fmt="JPEG"):
    a = np.full((400, 600, 3), 240, np.uint8)
    a[100:300, 150:450] = (200, 120, 30)
    b = io.BytesIO()
    Image.fromarray(a).save(b, fmt)
    return b.getvalue()


def post(data, name="a.jpg"):
    return client.post("/analyze", files={"image": (name, data)})


def test_rejects_bad_files(monkeypatch):
    assert post(b"not an image").status_code == 400
    assert post(picture("GIF")).status_code == 415


def test_missing_key_is_reported_not_faked(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = post(picture())
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]


def test_recognise_falls_back_when_model_is_overloaded(monkeypatch):
    calls = []
    statuses = iter([503, 503, 200])

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def post(self, url, **_):
            calls.append(url)
            status = next(statuses)
            payload = ({"candidates": [{"content": {"parts": [{"text": '{"items": []}'}]}}]}
                       if status == 200 else {"error": {"message": "busy"}})
            return httpx.Response(status, json=payload, request=httpx.Request("POST", url))

    async def no_wait(_):
        pass

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "busy-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "available-model")
    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **_: Client())
    monkeypatch.setattr(vision.asyncio, "sleep", no_wait)

    assert asyncio.run(vision.recognise(b"jpeg")) == {"items": []}
    assert [url.rsplit("/", 1)[-1] for url in calls] == [
        "busy-model:generateContent", "busy-model:generateContent", "available-model:generateContent",
    ]


def test_recognise_does_not_fallback_on_quota(monkeypatch):
    calls = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def post(self, url, **_):
            calls.append(url)
            return httpx.Response(429, json={"error": {"message": "quota"}},
                                  request=httpx.Request("POST", url))

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "primary-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "fallback-model")
    monkeypatch.setattr(vision.httpx, "AsyncClient", lambda **_: Client())

    try:
        asyncio.run(vision.recognise(b"jpeg"))
        assert False, "Expected VisionError"
    except vision.VisionError as exc:
        assert exc.status == 429
    assert len(calls) == 1


def test_pipeline_cleans_model_output(monkeypatch):
    async def fake(_):
        return {"items": [{"name": "Rice", "confidence": 7, "grams": -5, "box_2d": [200, 200, 800, 800]},
                          {"name": "", "confidence": 1, "grams": 1, "box_2d": []},
                          {"name": "Dal", "confidence": 0.4, "grams": "x", "box_2d": [1, 2]}]}
    monkeypatch.setattr(main, "recognise", fake)
    items = post(picture("PNG"), "a.png").json()["items"]
    assert [i["name"] for i in items] == ["Rice", "Dal"]
    assert items[0]["confidence"] == 1 and items[0]["grams"] == 1
    assert items[1]["grams"] == 100 and items[1]["segmentation"] is None


def test_segmentation_outlines_object():
    a = np.full((400, 600, 3), 240, np.uint8)
    a[100:300, 150:450] = (30, 120, 200)
    s = segment(a, [200, 200, 800, 800])
    assert s["polygon"] and abs(s["area_fraction"] - 0.25) < 0.03


def test_evaluation_scoring():
    c, t, p, e = score([("rice", 100), ("dal", 50)], [{"name": "Boiled rice", "grams": 120}])
    assert (c, t, p) == (1, 2, 1) and round(e[0]) == 20
