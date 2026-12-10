"""Reads the configuration from its YAML file and applies the per-machine overrides."""

from __future__ import annotations

from pathlib import Path

import yaml

from .modelo import Config, parse_config

# Deployment details that change per machine, not per plant: where the model runs.
ENV_OVERRIDES = {"POI_PROVIDER_URL": "url", "POI_PROVIDER_MODEL": "model"}
# And which model answers the trials, if not the same one (POI_TRIAL_PROVIDER=gemini).
TRIAL_KEYS = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}


def load_config(path: str | Path, environ: dict[str, str] | None = None) -> Config:
    import os

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    env = os.environ if environ is None else environ
    if isinstance(raw, dict) and isinstance(raw.get("provider"), dict):
        for variable, key in ENV_OVERRIDES.items():
            if env.get(variable):
                raw["provider"][key] = env[variable]
    if isinstance(raw, dict) and env.get("POI_TRIAL_PROVIDER"):
        kind = env["POI_TRIAL_PROVIDER"]
        raw["trial_provider"] = {
            "kind": kind,
            "model": env.get("POI_TRIAL_MODEL", ""),
            "url": env.get("POI_TRIAL_URL") or None,
            "api_key_env": TRIAL_KEYS.get(kind),
            "retries": int(env.get("POI_TRIAL_RETRIES", "1")),
        }
    return parse_config(raw)
