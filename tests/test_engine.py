import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from owl.engine import Engine
from owl.filters import filter_dets, iou, Det
from owl.weights import fetch, weights_dir

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def engines():
    cache = {}

    def get(model):
        if model not in cache:
            try:
                cache[model] = Engine(model, fetch(model, weights_dir()))
            except Exception as e:
                pytest.skip(f"weights unavailable: {e}")
        return cache[model]
    return get


def frame(name):
    return np.asarray(Image.open(FIX / "frames" / f"{name}.jpg").convert("RGB"))


def test_detect_finds_phone(engines):
    dets = filter_dets(engines("owlv2").detect(frame("phone-wrist"), ["phone", "cell phone"]), 0.1, 0.3, 50)
    truth = json.loads((FIX / "truth" / "phone-wrist.json").read_text())["objects"][0]["box"]
    assert len(dets) == 1
    assert iou(dets[0], Det("", 0, *truth)) >= 0.5


def test_labels_map_to_phrases(engines):
    dets = engines("owlvit-b32").detect(frame("dishes-wrist"), ["mug", "bowl"])
    assert dets and {d.label for d in dets} <= {"mug", "bowl"}


def test_long_and_many_phrases(engines):
    e, img = engines("owlvit-b32"), frame("dishes-wrist")
    e.detect(img, [" ".join(["red"] * 40)])
    e.detect(img, [f"thing {i}" for i in range(20)])


def test_small_and_portrait_images(engines):
    e = engines("owlvit-b32")
    img = frame("dishes-wrist")
    for im in (img[:48, :64], np.ascontiguousarray(img[:640, :480])):
        h, w = im.shape[:2]
        for d in e.detect(im, ["mug"]):
            assert 0 <= d.x0 <= d.x1 <= w and 0 <= d.y0 <= d.y1 <= h


def test_gray_and_rgba_input(engines):
    e, img = engines("owlvit-b32"), frame("dishes-wrist")
    gray = np.asarray(Image.fromarray(img).convert("L"))
    rgba = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    for src in (gray, rgba):
        want = e.detect(np.asarray(Image.fromarray(src).convert("RGB")), ["mug", "bowl"])
        got = e.detect(src, ["mug", "bowl"])
        assert want and [d.label for d in got] == [d.label for d in want]
        for g, w in zip(got, want):
            assert max(abs(g.x0 - w.x0), abs(g.y0 - w.y0), abs(g.x1 - w.x1), abs(g.y1 - w.y1)) <= 1
