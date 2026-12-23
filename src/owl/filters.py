from dataclasses import dataclass


@dataclass(frozen=True)
class Det:
    label: str
    score: float
    x0: float
    y0: float
    x1: float
    y1: float


def _area(d: Det) -> float:
    return max(0.0, d.x1 - d.x0) * max(0.0, d.y1 - d.y0)


def _inter(a: Det, b: Det) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def iou(a: Det, b: Det) -> float:
    i = _inter(a, b)
    u = _area(a) + _area(b) - i
    return i / u if u > 0 else 0.0


CHILD_SCORE = 0.8  # a group box scores about like its members; text on a flyer scores well below it


def _holds_centre(box: Det, other: Det) -> bool:
    if other.score < CHILD_SCORE * box.score:
        return False
    cx, cy = (other.x0 + other.x1) / 2, (other.y0 + other.y1) / 2
    return box.x0 <= cx <= box.x1 and box.y0 <= cy <= box.y1


def _mostly_inside(d: Det, other: Det) -> bool:
    a = _area(d)
    return a > 0 and _inter(d, other) / a >= 0.9


def filter_dets(dets: list[Det], min_confidence: float, nms_iou: float, max_detections: int) -> list[Det]:
    """Threshold, class-agnostic NMS, group-box drop, part-box drop, cap. Highest score first.

    NMS suppresses a box only when IoU > nms_iou (strict).
    Group rule is greedy, largest box first (ties: higher score first): drop a box holding the
    centres of >= 2 other boxes still kept whose score is >= 0.8 x its own (low-scoring text boxes on a
    flyer do not make the flyer a group). Part rule is greedy, smallest box first (ties: lower
    score first): drop a box >= 90 % inside another box still kept.
    """
    kept: list[Det] = []
    for d in sorted((d for d in dets if d.score >= min_confidence), key=lambda d: -d.score):
        if all(iou(d, k) <= nms_iou for k in kept):
            kept.append(d)
    for d in sorted(kept, key=lambda d: (-_area(d), -d.score)):
        if sum(_holds_centre(d, o) for o in kept if o is not d) >= 2:
            kept.remove(d)
    for d in sorted(kept, key=lambda d: (_area(d), d.score)):
        if any(_mostly_inside(d, o) for o in kept if o is not d):
            kept.remove(d)
    return kept[:max_detections]
