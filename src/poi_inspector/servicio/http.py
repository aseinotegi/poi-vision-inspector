"""Fetching the photo a message points to (the only HTTP of the service)."""

from __future__ import annotations

import base64
from typing import Any

import httpx

HTTP_ERRORS = httpx.HTTPError


def new_client() -> httpx.Client:
    return httpx.Client(timeout=15)


def load_image(photo: dict[str, Any], client: httpx.Client) -> tuple[bytes, str]:
    if "image_b64" in photo:
        return base64.b64decode(photo["image_b64"]), photo.get("mime", "image/jpeg")
    if "image_url" in photo:
        response = client.get(photo["image_url"])
        response.raise_for_status()
        return response.content, response.headers.get("content-type", "image/jpeg").split(";")[0]
    raise ValueError("photo message without 'image_url' or 'image_b64'")
