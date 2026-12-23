import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from owl import engine as engine_mod
from owl.engine import Engine
from owl.filters import Det, filter_dets, iou
from owl.weights import fetch, weights_dir

FIX = Path(__file__).parent / "fixtures"
BARS = json.loads((FIX / "bars.json").read_text())
PHRASES = json.loads((FIX / "phrases.json").read_text())
CASES = [(m, f, n) for m, fr in BARS.items() for f, n in fr.items()]
_engines, _ms = {}, {}
# Strict xfail so a fix shows up as XPASS. Group-before-NMS order was tried and did not help (still 4).
KNOWN = {
    ("owlvit-b32", "gso_toys-wrist"): "OWL-ViT B/32 limit: the fire truck and green toy score 0.13-0.15 and lose to larger 0.45-0.48 boxes at nms_iou 0.3",
    ("owlvit-b32", "envelopes-table"): "OWL-ViT B/32 limit: finds no single envelopes here and returns one ~0.13 box around the whole set, which the group rule cannot drop",
}


@pytest.fixture(scope="module", autouse=True)
def _mean_ms():
    yield
    for m, v in _ms.items():
        print(f"\nMEAN {m} ms/frame={sum(v) / len(v):.0f} over {len(v)} frames")


def matched(dets, truth):
    """Truth objects matched by a distinct box at IoU >= 0.5 (greedy, each box used once)."""
    free, n = list(dets), 0
    for obj in truth:
        t = Det("", 0, *obj["box"])
        best = max(free, key=lambda d: iou(d, t), default=None)
        if best is not None and iou(best, t) >= 0.5:
            free.remove(best)
            n += 1
    return n


def _centre_in(d, o):
    cx, cy = (o["box"][0] + o["box"][2]) / 2, (o["box"][1] + o["box"][3]) / 2
    return d.x0 <= cx <= d.x1 and d.y0 <= cy <= d.y1


def false_kinds(dets, truth, envelopes):
    """Kept boxes that are a group box (matches no truth object, holds >= 2 centres) or text on an envelope."""
    t_dets = [Det("", 0, *o["box"]) for o in truth]
    bad = []
    for d in dets:
        if not any(iou(d, t) >= 0.5 for t in t_dets) and sum(_centre_in(d, o) for o in truth) >= 2:
            bad.append(("group", d))
        if envelopes:
            for t in t_dets:
                area, ta = (d.x1 - d.x0) * (d.y1 - d.y0), (t.x1 - t.x0) * (t.y1 - t.y0)
                inter = max(0, min(d.x1, t.x1) - max(d.x0, t.x0)) * max(0, min(d.y1, t.y1) - max(d.y0, t.y0))
                if area > 0 and inter >= 0.9 * area and area < 0.5 * ta:
                    bad.append(("text", d))
    return bad


@pytest.mark.accuracy
@pytest.mark.parametrize("model,frame,bar", CASES, ids=[f"{m}-{f}" for m, f, _ in CASES])
def test_bars(request, model, frame, bar):
    if (model, frame) in KNOWN:
        request.applymarker(pytest.mark.xfail(reason=KNOWN[model, frame], strict=True))
    if model not in _engines:
        _engines[model] = Engine(model, fetch(model, weights_dir()))
    img = np.asarray(Image.open(FIX / "frames" / f"{frame}.jpg").convert("RGB"))
    truth = json.loads((FIX / "truth" / f"{frame}.json").read_text())["objects"]
    phrases = PHRASES[frame.rsplit("-", 1)[0]]
    _engines[model].detect(img, phrases)  # warm-up
    t = time.perf_counter()
    dets = filter_dets(_engines[model].detect(img, phrases), 0.1, 0.3, 50)
    _ms.setdefault(model, []).append((time.perf_counter() - t) * 1000)
    got = matched(dets, truth)
    print(f"\nRESULT template={engine_mod.QUERY_TEMPLATE!r} {model} {frame} matched={got} bar={bar} ms={_ms[model][-1]:.0f}")
    assert got >= bar
    assert not false_kinds(dets, truth, frame.startswith("envelopes")), "group or text box survived filtering"
