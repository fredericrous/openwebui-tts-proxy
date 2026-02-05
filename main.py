"""OpenWebUI TTS Proxy — detects language and routes to the right Kokoro voice."""

import logging
import os
from contextlib import asynccontextmanager

import httpx
import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from langdetect import detect

logger = logging.getLogger("tts-proxy")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SPEACHES_URL = os.environ.get("SPEACHES_URL", "http://localhost:8001")
CONFIG_PATH = os.environ.get("CONFIG_PATH", "config.yaml")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


config: dict = {}
http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global config, http_client
    config = load_config(CONFIG_PATH)
    http_client = httpx.AsyncClient(base_url=SPEACHES_URL, timeout=120.0)
    logger.info("Config loaded: %s", config)
    yield
    await http_client.aclose()


app = FastAPI(lifespan=lifespan)


def pick_voice_and_model(text: str) -> tuple[str, str]:
    """Detect language and return (voice, model) for that language."""
    try:
        lang = detect(text)
        lang_key = lang.split("-")[0]  # normalise e.g. "fr" from "fr-FR"
    except Exception:
        lang_key = "unknown"

    languages = config.get("languages", {})
    lang_cfg = languages.get(lang_key, {})
    voice = lang_cfg.get("voice", config.get("default_voice", "af_heart"))
    model = lang_cfg.get("model", config.get("model", ""))
    logger.info("Detected lang=%s -> voice=%s model=%s", lang_key, voice, model)
    return voice, model


@app.api_route("/health", methods=["GET", "HEAD"])
async def health():
    return {"status": "ok"}


@app.post("/v1/audio/speech")
async def speech(request: Request):
    body = await request.json()
    text = body.get("input", "")

    # Only override voice/model when the caller asks for auto-detection
    voice = body.get("voice", "")
    if voice == "auto" or not voice:
        detected_voice, detected_model = pick_voice_and_model(text)
        body["voice"] = detected_voice
        body["model"] = detected_model
    elif "model" not in body or not body["model"]:
        body["model"] = config.get("model", "")

    logger.info("Forwarding speech request: voice=%s model=%s len(text)=%d",
                body["voice"], body.get("model"), len(text))

    upstream = await http_client.post("/v1/audio/speech", json=body)

    if upstream.status_code != 200:
        return Response(content=upstream.content, status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type", "application/json"))

    return Response(
        content=upstream.content,
        status_code=200,
        media_type=upstream.headers.get("content-type", "audio/mpeg"),
    )


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy(request: Request, path: str):
    """Pass-through proxy for all other endpoints (e.g. GET /v1/models)."""
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in ("host", "content-length", "transfer-encoding")}

    upstream = await http_client.request(
        method=request.method,
        url=f"/{path}",
        content=body if body else None,
        headers=headers,
        params=dict(request.query_params),
    )

    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
    )
