import asyncio
import io
import threading
import time

import pytest
from PIL import Image
from viam.components.camera import Camera
from viam.media.video import ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.utils import dict_to_struct

import models.detector as det_mod
from models.detector import Detector
from owl.filters import Det

GOOD = {"cameras": ["cam"], "labels": ["mug", "phone"]}


class FakeEngine:
    def __init__(self, model="owlv2"):
        self.model, self.calls = model, []
        self.gate = None

    def detect(self, image, labels):
        self.calls.append((image, list(labels)))
        if self.gate:
            self.gate.wait(5)
        return [Det(labels[0], 0.9, 1, 2, 30, 40)]


class FakeCamera(Camera):
    def __init__(self):
        super().__init__("cam")

    async def get_images(self, *, filter_source_names=None, extra=None, timeout=None, **kw):
        return [png(Image.new("RGB", (64, 48)), "PNG")], None

    async def get_image(self, *a, **k): raise NotImplementedError
    async def get_point_cloud(self, *a, **k): raise NotImplementedError
    async def get_properties(self, *a, **k): raise NotImplementedError


def png(im, fmt):
    b = io.BytesIO()
    im.save(b, fmt)
    return ViamImage(b.getvalue(), "image/png" if fmt == "PNG" else "image/jpeg")


@pytest.fixture
def engines(monkeypatch):
    made = []
    monkeypatch.setattr(det_mod, "fetch", lambda model, cache, on_state=None: {})

    def build(model, files):
        e = FakeEngine(model)
        made.append(e)
        return e
    monkeypatch.setattr(det_mod, "Engine", build)
    return made


def make(attrs=GOOD):
    deps = {ResourceName(namespace="rdk", type="component", subtype="camera", name="cam"): FakeCamera()}
    return Detector.new(ComponentConfig(name="d", attributes=dict_to_struct(attrs)), deps)


def reconfigure(svc, attrs):
    svc.reconfigure(ComponentConfig(name="d", attributes=dict_to_struct(attrs)), svc.deps)


async def ready(svc, state="ready"):
    for _ in range(100):
        if (await svc.do_command({"status": True}))["state"] == state:
            return
        await asyncio.sleep(0.05)
    raise AssertionError(await svc.do_command({"status": True}))


IMG = png(Image.new("RGB", (64, 48)), "PNG")


async def test_extra_labels_override_once(engines):
    svc = make()
    await ready(svc)
    out = await svc.get_detections(IMG, extra={"labels": ["bowl"]})
    assert out[0].class_name == "bowl" and out[0].x_max == 30
    await svc.get_detections(IMG)
    assert [c[1] for c in engines[0].calls] == [["bowl"], ["mug", "phone"]]


@pytest.mark.parametrize("bad", [[], "bowl", ["  "]])
async def test_extra_labels_invalid(engines, bad):
    svc = make()
    await ready(svc)
    with pytest.raises(ValueError, match="labels"):
        await svc.get_detections(IMG, extra={"labels": bad})
    assert not engines[0].calls


async def test_not_ready_raises(monkeypatch):
    go, started, checked = threading.Event(), threading.Event(), threading.Event()

    def slow_fetch(model, cache, on_state=None):
        checked.wait(5)  # hold in "loading" until the test has asserted it
        on_state("downloading")
        started.set()
        go.wait(5)
        return {}
    monkeypatch.setattr(det_mod, "fetch", slow_fetch)
    monkeypatch.setattr(det_mod, "Engine", lambda m, f: FakeEngine(m))
    svc = make()
    assert (await svc.do_command({"status": True}))["state"] == "loading"  # cached weights never show downloading
    checked.set()
    await asyncio.to_thread(started.wait, 5)
    with pytest.raises(RuntimeError, match="downloading"):
        await svc.get_detections(IMG)
    assert (await svc.do_command({"status": True}))["state"] == "downloading"
    go.set()
    await ready(svc)


async def test_failed_state_reports_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(det_mod, "fetch", boom)
    svc = make()
    await ready(svc, "failed")
    st = await svc.do_command({"status": True})
    assert "disk full" in st["error"]
    with pytest.raises(RuntimeError, match="failed"):
        await svc.get_detections(IMG)
    # retried on the next reconfigure
    monkeypatch.setattr(det_mod, "fetch", lambda *a, **k: {})
    monkeypatch.setattr(det_mod, "Engine", lambda m, f: FakeEngine(m))
    reconfigure(svc, GOOD)
    await ready(svc)


async def test_failed_download_retries_after_60s(monkeypatch):
    now, calls = [1000.0], []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("offline")
        return {}
    monkeypatch.setattr(det_mod.time, "time", lambda: now[0])
    monkeypatch.setattr(det_mod, "fetch", flaky)
    monkeypatch.setattr(det_mod, "Engine", lambda m, f: FakeEngine(m))
    svc = make()
    await ready(svc, "failed")
    now[0] += 59
    with pytest.raises(RuntimeError, match="failed"):
        await svc.get_detections(IMG)
    assert len(calls) == 1  # too soon
    now[0] += 2
    with pytest.raises(RuntimeError, match="failed"):  # the call that triggers the retry still raises
        await svc.get_detections(IMG)
    await ready(svc)
    assert len(calls) == 2
    assert len(await svc.get_detections(IMG)) == 1


async def test_call_during_reconfigure(monkeypatch):
    built, release = [], threading.Event()

    def fetch(model, cache, on_state=None):
        if model == "owlvit-b32":
            release.wait(10)  # the new model stays unprepared until the mid-switch call is done
        return {}

    def build(model, files):
        built.append(FakeEngine(model))
        return built[-1]
    monkeypatch.setattr(det_mod, "fetch", fetch)
    monkeypatch.setattr(det_mod, "Engine", build)
    svc = make()
    await ready(svc)
    old = built[0]
    old.gate = threading.Event()
    inflight = asyncio.create_task(svc.get_detections(IMG))
    while not old.calls:
        await asyncio.sleep(0.01)
    reconfigure(svc, {**GOOD, "model": "owlvit-b32"})
    with pytest.raises(RuntimeError, match="not ready"):
        await svc.get_detections(IMG)
    old.gate.set()
    assert (await inflight)[0].class_name == "mug"  # finished on the old engine
    release.set()
    await ready(svc)
    await svc.get_detections(IMG)
    assert len(old.calls) == 1 and len(built[1].calls) == 1 and built[1].model == "owlvit-b32"


async def test_inference_never_overlaps(engines):
    svc = make()
    await ready(svc)
    eng, lock = engines[0], threading.Lock()
    state = {"now": 0, "max": 0}
    orig = eng.detect

    def detect(image, labels):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return orig(image, labels)
    eng.detect = detect
    await asyncio.gather(*(svc.get_detections(IMG) for _ in range(4)))
    assert len(eng.calls) == 4 and state["max"] == 1


def test_overrides_match_sdk_signatures():
    import inspect
    from viam.services.vision import Vision
    for name in ("get_detections", "get_detections_from_camera", "get_classifications",
                 "get_classifications_from_camera", "get_detections_3d", "get_object_point_clouds",
                 "get_properties", "do_command", "capture_all_from_camera"):
        want, got = inspect.signature(getattr(Vision, name)), inspect.signature(getattr(Detector, name))
        assert [(p.name, p.kind, p.default) for p in got.parameters.values()] == \
               [(p.name, p.kind, p.default) for p in want.parameters.values()], name


async def test_capture_all_accepts_every_keyword_the_sdk_handler_passes(engines):
    svc = make()
    await ready(svc)
    r = await svc.capture_all_from_camera("cam", return_image=True, return_classifications=False, return_detections=True,
                                          return_object_point_clouds=False, return_detections_3d=False, extra=None, timeout=None)
    assert r.detections
    with pytest.raises(NotImplementedError):
        await svc.capture_all_from_camera("cam", return_detections_3d=True)


async def test_normalized_boxes(engines):
    svc = make()
    await ready(svc)
    d = (await svc.get_detections(IMG))[0]  # fake box 1,2,30,40 in a 64x48 image
    assert (d.x_min_normalized, d.y_min_normalized, d.x_max_normalized, d.y_max_normalized) == pytest.approx(
        (1 / 64, 2 / 48, 30 / 64, 40 / 48))


async def test_same_model_reconfigure_keeps_engine(engines):
    svc = make()
    await ready(svc)
    reconfigure(svc, {**GOOD, "labels": ["cup"]})
    assert len(engines) == 1
    await svc.get_detections(IMG)
    assert engines[0].calls[0][1] == ["cup"]


async def test_rgba_and_gray_images(engines):
    svc = make()
    await ready(svc)
    await svc.get_detections(png(Image.new("RGBA", (64, 48), (1, 2, 3, 0)), "PNG"))
    await svc.get_detections(png(Image.new("L", (64, 48)), "JPEG"))
    for arr, _ in engines[0].calls:
        assert arr.shape == (48, 64, 3) and arr.dtype.name == "uint8"


async def test_camera_not_configured(engines):
    svc = make()
    with pytest.raises(ValueError, match="other"):
        await svc.get_detections_from_camera("other")


async def test_capture_all(engines):
    svc = make()
    await ready(svc)
    r = await svc.capture_all_from_camera("cam", return_image=True, return_detections=True)
    assert r.image is not None and r.detections[0].class_name == "mug"
    for kw in ({"return_classifications": True}, {"return_object_point_clouds": True}):
        with pytest.raises(NotImplementedError):
            await svc.capture_all_from_camera("cam", **kw)
    with pytest.raises(NotImplementedError):
        await svc.get_classifications(IMG, 1)
    with pytest.raises(NotImplementedError):
        await svc.get_detections_3d("cam")
    with pytest.raises(NotImplementedError):
        await svc.get_object_point_clouds("cam")


async def test_status_fields(engines):
    svc = make()
    await ready(svc)
    assert set(await svc.do_command({"status": True})) == {"model", "state", "error", "labels", "last_read_ms"}
