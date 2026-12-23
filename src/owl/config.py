"""Attribute parsing; every error names the attribute."""
from dataclasses import dataclass
from typing import Mapping

from .weights import MODELS


@dataclass(frozen=True)
class Settings:
    cameras: tuple[str, ...]
    labels: tuple[str, ...]
    model: str
    min_confidence: float
    nms_iou: float
    max_detections: int


def _names(attr: str, value) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"`{attr}` must be a non-empty list of strings")
    if any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"`{attr}` must contain only non-blank strings")
    return tuple(value)


def parse_labels(value) -> tuple[str, ...]:
    return _names("labels", value)


def _unit(attrs: Mapping, name: str, default: float) -> float:
    v = attrs.get(name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
        raise ValueError(f"`{name}` must be a number between 0 and 1")
    return float(v)


def parse_attrs(attrs: Mapping) -> Settings:
    model = attrs.get("model", "owlv2")
    if not isinstance(model, str) or model not in MODELS:
        raise ValueError(f"`model` must be one of {sorted(MODELS)}")
    n = attrs.get("max_detections", 50)
    if isinstance(n, bool) or not isinstance(n, (int, float)) or n != int(n) or n < 1:
        raise ValueError("`max_detections` must be an integer >= 1")
    return Settings(
        cameras=_names("cameras", attrs.get("cameras")),
        labels=parse_labels(attrs.get("labels")),
        model=model,
        min_confidence=_unit(attrs, "min_confidence", 0.1),
        nms_iou=_unit(attrs, "nms_iou", 0.3),
        max_detections=int(n),
    )
