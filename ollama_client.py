"""Talks to the local Ollama server over its REST API.

Only ever contacts this PC (127.0.0.1), so photos and wardrobe data stay local.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass

import requests

BASE_URL = "http://127.0.0.1:11434"
CONNECT_TIMEOUT_SECONDS = 3
QUICK_TIMEOUT_SECONDS = 10
# Generous, because the first request has to load the model into memory.
GENERATE_TIMEOUT_SECONDS = 300


class OllamaError(Exception):
    """A problem the user can be told about (Ollama not running, model error, bad answer)."""


@dataclass(frozen=True)
class Model:
    name: str
    capabilities: tuple[str, ...] = ()

    @property
    def vision(self) -> bool:
        return "vision" in self.capabilities

    @property
    def text(self) -> bool:
        return "completion" in self.capabilities

    @property
    def thinking(self) -> bool:
        return "thinking" in self.capabilities


def _call(method: str, path: str, payload: dict | None = None, read_timeout: int = QUICK_TIMEOUT_SECONDS) -> dict:
    try:
        response = requests.request(
            method, BASE_URL + path, json=payload, timeout=(CONNECT_TIMEOUT_SECONDS, read_timeout)
        )
    except requests.ConnectionError as exc:
        raise OllamaError("Ollama is not running. Start the Ollama app and try again.") from exc
    except requests.Timeout as exc:
        raise OllamaError("The model took too long to answer. Try again, or pick a smaller model.") from exc
    except requests.RequestException as exc:
        raise OllamaError(f"Could not talk to Ollama: {exc}") from exc

    try:
        data = response.json()
    except ValueError:
        data = None
    if response.status_code >= 400:
        detail = data.get("error") if isinstance(data, dict) else None
        raise OllamaError(f"Ollama reported an error: {detail or f'HTTP {response.status_code}'}")
    if not isinstance(data, dict):
        raise OllamaError("Ollama returned data in an unexpected shape.")
    return data


def list_models() -> list[Model]:
    """Every installed model with what it can do (for example "vision")."""
    models = []
    for row in _call("GET", "/api/tags").get("models") or []:
        name = row.get("name") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name:
            continue
        try:
            details = _call("POST", "/api/show", {"model": name})
        except OllamaError:
            continue  # one unreadable model should not hide the others
        capabilities = details.get("capabilities")
        models.append(Model(name, tuple(str(c) for c in capabilities) if isinstance(capabilities, list) else ()))
    return models


def chat_json(
    model: Model,
    prompt: str,
    schema: dict,
    images: tuple[bytes, ...] = (),
    context_size: int | None = None,
) -> dict:
    """Ask a model one question and get back a JSON object shaped by the schema.

    context_size overrides the model's context window; leave it as None to keep the
    model's own setting (changing it makes Ollama reload the model).
    """
    message: dict = {"role": "user", "content": prompt}
    if images:
        message["images"] = [base64.b64encode(image).decode("ascii") for image in images]
    payload: dict = {
        "model": model.name,
        "messages": [message],
        "stream": False,
        "format": schema,
        "options": {"temperature": 0},
    }
    if context_size:
        payload["options"]["num_ctx"] = context_size
    if model.thinking:
        payload["think"] = False  # a direct answer is faster and all we need

    data = _call("POST", "/api/chat", payload, read_timeout=GENERATE_TIMEOUT_SECONDS)
    try:
        result = json.loads(data["message"]["content"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OllamaError("The model gave an answer that could not be read. Try again or pick another model.") from exc
    if not isinstance(result, dict):
        raise OllamaError("The model gave an answer that could not be read. Try again or pick another model.")
    return result
