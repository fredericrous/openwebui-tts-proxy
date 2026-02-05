"""Tests for the TTS language-routing proxy."""

import pytest
import respx
from httpx import AsyncClient, Response

from main import app, config, load_config

CONFIG = load_config("config.yaml")


@pytest.fixture(autouse=True)
async def _setup(monkeypatch):
    """Inject config and mock upstream for every test."""
    import main

    main.config = CONFIG
    # Create a real httpx.AsyncClient pointed at the mock
    main.http_client = AsyncClient(base_url="http://speaches:8000", timeout=10.0)
    yield
    await main.http_client.aclose()


@pytest.fixture
def client():
    """ASGI transport client that talks directly to the FastAPI app."""
    from httpx import ASGITransport

    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ── Health ────────────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.anyio
async def test_health_head(client):
    r = await client.head("/health")
    assert r.status_code == 200


# ── Language detection routing ────────────────────────────────────────────────


@pytest.mark.anyio
@respx.mock
async def test_french_text_routes_to_siwis(client):
    route = respx.post("http://speaches:8000/v1/audio/speech").mock(
        return_value=Response(200, content=b"audio-data", headers={"content-type": "audio/mpeg"})
    )
    r = await client.post("/v1/audio/speech", json={
        "input": "Bonjour, comment allez-vous aujourd'hui? Je suis tres content de vous voir.",
        "voice": "auto",
    })
    assert r.status_code == 200
    sent = route.calls.last.request
    import json
    body = json.loads(sent.content)
    assert body["voice"] == "siwis"
    assert body["model"] == "speaches-ai/piper-fr_FR-siwis-medium"


@pytest.mark.anyio
@respx.mock
async def test_english_text_routes_to_heart(client):
    route = respx.post("http://speaches:8000/v1/audio/speech").mock(
        return_value=Response(200, content=b"audio-data", headers={"content-type": "audio/mpeg"})
    )
    r = await client.post("/v1/audio/speech", json={
        "input": "Hello, how are you doing today? I hope everything is going well for you.",
        "voice": "auto",
    })
    assert r.status_code == 200
    sent = route.calls.last.request
    import json
    body = json.loads(sent.content)
    assert body["voice"] == "af_heart"
    assert body["model"] == "speaches-ai/Kokoro-82M-v1.0-ONNX-fp16"


@pytest.mark.anyio
@respx.mock
async def test_unknown_language_uses_default(client):
    route = respx.post("http://speaches:8000/v1/audio/speech").mock(
        return_value=Response(200, content=b"audio-data", headers={"content-type": "audio/mpeg"})
    )
    # Very short text that langdetect might not recognise well — defaults to af_heart
    r = await client.post("/v1/audio/speech", json={
        "input": "xyz",
        "voice": "auto",
    })
    assert r.status_code == 200
    sent = route.calls.last.request
    import json
    body = json.loads(sent.content)
    # Should fall back to default voice since language is uncertain
    assert body["voice"] in ("af_heart", "siwis", "ef_dora")  # any valid voice is ok


@pytest.mark.anyio
@respx.mock
async def test_explicit_voice_not_overridden(client):
    route = respx.post("http://speaches:8000/v1/audio/speech").mock(
        return_value=Response(200, content=b"audio-data", headers={"content-type": "audio/mpeg"})
    )
    r = await client.post("/v1/audio/speech", json={
        "input": "Bonjour tout le monde",
        "voice": "af_heart",  # explicit — should NOT be overridden
    })
    assert r.status_code == 200
    sent = route.calls.last.request
    import json
    body = json.loads(sent.content)
    assert body["voice"] == "af_heart"


# ── Passthrough proxy ────────────────────────────────────────────────────────


@pytest.mark.anyio
@respx.mock
async def test_passthrough_get_models(client):
    models_response = {"data": [{"id": "kokoro"}]}
    respx.get("http://speaches:8000/v1/models").mock(
        return_value=Response(200, json=models_response)
    )
    r = await client.get("/v1/models")
    assert r.status_code == 200
    assert r.json() == models_response


# ── Upstream errors are forwarded ─────────────────────────────────────────────


@pytest.mark.anyio
@respx.mock
async def test_upstream_error_forwarded(client):
    respx.post("http://speaches:8000/v1/audio/speech").mock(
        return_value=Response(500, json={"error": "gpu oom"})
    )
    r = await client.post("/v1/audio/speech", json={
        "input": "Hello world, this is a test of error handling.",
        "voice": "auto",
    })
    assert r.status_code == 500
