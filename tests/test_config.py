import pytest

from owl.config import parse_attrs, parse_labels

OK = {"cameras": ["cam"], "labels": ["mug"]}


def test_defaults():
    s = parse_attrs(OK)
    assert (s.cameras, s.labels, s.model) == (("cam",), ("mug",), "owlv2")
    assert (s.min_confidence, s.nms_iou, s.max_detections) == (0.1, 0.3, 50)


def test_overrides():
    s = parse_attrs({**OK, "model": "owlvit-b32", "min_confidence": 0, "nms_iou": 1, "max_detections": 3.0})
    assert (s.model, s.min_confidence, s.nms_iou, s.max_detections) == ("owlvit-b32", 0.0, 1.0, 3)


@pytest.mark.parametrize("attr,value", [
    ("cameras", None), ("cameras", []), ("cameras", "cam"), ("cameras", [""]),
    ("labels", None), ("labels", []), ("labels", "mug"), ("labels", ["mug", " "]), ("labels", ["mug", 1]),
    ("model", "yolo"), ("model", 3), ("model", ["owlv2"]), ("model", {}),
    ("min_confidence", -0.1), ("min_confidence", 1.5), ("min_confidence", "0.1"), ("min_confidence", True),
    ("nms_iou", -1), ("nms_iou", 2), ("nms_iou", "x"),
    ("max_detections", 0), ("max_detections", -5), ("max_detections", 2.5), ("max_detections", "9"),
])
def test_bad_attribute_is_named(attr, value):
    attrs = {**OK, attr: value}
    if value is None:
        attrs.pop(attr)
    with pytest.raises(ValueError, match=attr):
        parse_attrs(attrs)


@pytest.mark.parametrize("v", [[], "bowl", ["  "], None, [3]])
def test_parse_labels_invalid(v):
    with pytest.raises(ValueError, match="labels"):
        parse_labels(v)
