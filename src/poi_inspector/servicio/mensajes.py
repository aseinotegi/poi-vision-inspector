"""The messages the service publishes: pure functions from an inspection to a UNS payload."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from ..inspeccion import REJECTED, Inspection, Inspector
from ..pregunta import build_question


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def now_iso() -> str:
    return _iso(datetime.now(timezone.utc))


def parse_time(raw: Any) -> datetime:
    if not isinstance(raw, str):
        raise ValueError("capture timestamp must be an ISO-8601 string")
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"invalid capture timestamp '{raw}'") from None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _execution_id(poi_id: str, image_id: str, captured_at: str, received_at: str) -> str:
    identity = "\0".join((poi_id, image_id, captured_at, received_at))
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def value_message(result: Inspection, timing: dict[str, Any]) -> dict[str, Any] | None:
    """The UNS message for the POI's value, or None if nothing should be published."""
    if result.value is None or result.quality == REJECTED:
        return None
    message = {
        "value": result.value,
        "ts": timing["captured_at"],
        "source": "inspector",
        "quality": result.quality,
        "status_reason": result.status_reason,
        "confidence": result.confidence,
        "model": result.trace.get("model"),
        **timing,
    }
    if result.unit:
        message["unit"] = result.unit
    return message


def inspection_message(result: Inspection, image_id: str, timing: dict[str, Any]) -> dict[str, Any]:
    body = result.to_dict()
    body.update(
        {
            "value": result.value,
            "ts": timing["processed_at"],
            "source": "inspector",
            "image": image_id,
            **timing,
        }
    )
    return body


def describe(config, inspector: Inspector) -> dict[str, Any]:
    """The inspector's configuration as a UNS message: model, and for every point of
    interest the exact prompt and JSON schema the model gets. No secrets: no keys, no URLs."""
    pois = {}
    for poi_id, poi in sorted(config.pois.items()):
        profile = config.profiles[poi.profile]
        question = build_question(poi, profile, config.language)
        pois[poi_id] = {
            "profile": poi.profile,
            "kind": profile.kind,
            "tag": poi.tag,
            "uns_topic": poi.uns_topic,
            "expect": poi.expect.model_dump() if poi.expect else None,
            "min_confidence": profile.min_confidence,
            "prompt": question.instruction,
            "schema": question.schema,
        }
    return {
        "value": inspector.prompt_fingerprint,
        "source": "inspector",
        "provider": config.provider.kind,
        "model": config.provider.model or config.provider.kind,
        "temperature": config.provider.temperature,
        "retries": config.provider.retries,
        "timeout_s": config.provider.timeout_s,
        "think": config.provider.think,
        "trial_provider": config.trial_provider.kind if config.trial_provider else config.provider.kind,
        "trial_model": (config.trial_provider or config.provider).model
        or (config.trial_provider or config.provider).kind,
        "profiles": {k: {"kind": v.kind, "description": v.description} for k, v in sorted(config.profiles.items())},
        "pois": pois,
    }
