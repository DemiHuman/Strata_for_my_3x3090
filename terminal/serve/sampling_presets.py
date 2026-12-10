"""Named sampling presets for the Strata serve layer (patched into our fork).

A request may carry ``"sampling_preset": "<name>"`` (or the header ``X-Strata-Preset``);
the fields of that preset are filled in ONLY where the request does not name them itself,
so an explicit value in the body always wins.  ``thinking``/``effort`` are never touched.
"""
from __future__ import annotations

PRESETS: dict[str, dict] = {
    # the Qwen4 dialect's own thinking defaults
    "default": {},
    "greedy":   {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "code":     {"temperature": 0.3,  "top_p": 0.90, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "prose":    {"temperature": 0.9,  "top_p": 0.95, "top_k": 40, "min_p": 0.0, "presence_penalty": 0.3, "repetition_penalty": 1.05},
    "precise":  {"temperature": 0.2,  "top_p": 0.80, "top_k": 10, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "creative": {"temperature": 1.15, "top_p": 1.0, "top_k": 60, "min_p": 0.0, "presence_penalty": 0.4, "repetition_penalty": 1.05},
}

_DEFAULT_PRESET = {"name": "default"}


def get_default() -> str:
    return _DEFAULT_PRESET["name"]


def set_default(name: str) -> str:
    name = str(name or "").strip().lower()
    if name in PRESETS:
        _DEFAULT_PRESET["name"] = name
    return _DEFAULT_PRESET["name"]


FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
          "repetition_penalty", "penalty_last_n")


def names() -> list[str]:
    return list(PRESETS)


def apply_preset(req: dict, header: str | None = None) -> dict:
    """Fill a preset's fields into `req` where the request names none; drop the preset key."""
    if not isinstance(req, dict):
        return req
    name = req.pop("sampling_preset", None) or req.pop("samplingPreset", None) or header
    if not name and _DEFAULT_PRESET["name"] != "default":
        name = _DEFAULT_PRESET["name"]
    if not name:
        return req
    name = str(name).strip().lower()
    preset = PRESETS.get(name)
    if preset is None:
        return req                       # unknown name: leave the request as it was
    for k, v in preset.items():
        if k in FIELDS and req.get(k) is None:
            req[k] = v
    return req
