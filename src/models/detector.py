"""devrel:owl-vision:detector: open-vocabulary object detection (OWLv2 / OWL-ViT) as a vision service."""
import asyncio
import threading
import time
from typing import ClassVar, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from typing_extensions import Self
from viam.components.camera import Camera
from viam.logging import getLogger
from viam.media.utils.pil import viam_to_pil_image
from viam.media.video import ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import PointCloudObject, ResourceName
from viam.proto.service.vision import Classification, Detection
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.vision import Vision
from viam.services.vision.vision import CaptureAllResult
from viam.utils import ValueTypes, struct_to_dict

from owl.config import parse_attrs, parse_labels
from owl.engine import Engine
from owl.filters import filter_dets
from owl.weights import fetch, weights_dir

LOGGER = getLogger(__name__)
RETRY_AFTER_S = 60


class Detector(Vision, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("devrel", "owl-vision"), "detector")

    def __init__(self, name: str):
        super().__init__(name)
        self._lock = threading.Lock()
        self._model = None
        self._engine = None
        self._state = "loading"
        self._error = None
        self._gen = 0
        self._failed_at = 0.0
        self._infer = threading.Lock()  # one inference at a time; more would oversubscribe the CPU
        self.last_ms = None

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        self = super().new(config, dependencies)
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return list(parse_attrs(struct_to_dict(config.attributes)).cameras), []

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        self.settings = parse_attrs(struct_to_dict(config.attributes))
        self.deps = dependencies
        with self._lock:
            if self._model == self.settings.model and self._state != "failed":
                return  # same model, loaded or still loading
            self._start(self.settings.model)

    def _start(self, model: str) -> None:
        """Begin preparing `model` in the background. Call with `_lock` held."""
        self._model, self._engine, self._state, self._error = model, None, "loading", None
        self._gen += 1
        threading.Thread(target=self._prepare, args=(self._gen, model), daemon=True).start()

    def _set(self, gen: int, **kw) -> None:
        with self._lock:
            if gen == self._gen:  # a newer reconfigure owns the state
                for k, v in kw.items():
                    setattr(self, k, v)

    def _prepare(self, gen: int, model: str) -> None:
        try:
            files = fetch(model, weights_dir(), lambda s: self._set(gen, _state=s))  # reports "downloading" only if it downloads
            engine = Engine(model, files)
            self._set(gen, _engine=engine, _state="ready")
        except Exception as e:  # fetch can leak OSError as well as WeightsError
            LOGGER.error(f"preparing {model} failed: {e}")
            self._set(gen, _state="failed", _error=str(e)[-1500:], _failed_at=time.time())

    def _camera(self, name: Optional[str]) -> Camera:
        name = name or self.settings.cameras[0]
        if name not in self.settings.cameras:
            raise ValueError(f"camera {name!r} is not in the `cameras` attribute")
        for rn, res in self.deps.items():
            if rn.name == name:
                return res
        raise ValueError(f"camera {name!r} was not found among dependencies")

    def _detect(self, image: ViamImage, extra) -> List[Detection]:
        settings = self.settings
        labels = settings.labels
        if extra and "labels" in extra:
            labels = parse_labels(extra["labels"])
        with self._lock:
            engine, state = self._engine, self._state
            if state == "failed" and time.time() - self._failed_at >= RETRY_AFTER_S:
                self._start(self._model)  # viam-server does not reconfigure on an unchanged config; retry here
        if engine is None:
            raise RuntimeError(f"model not ready: state is {state!r}")
        arr = np.array(viam_to_pil_image(image).convert("RGB"), dtype=np.uint8)
        with self._infer:
            t = time.time()
            raw = engine.detect(arr, list(labels))
            self.last_ms = round((time.time() - t) * 1000)
        h, w = arr.shape[:2]
        dets = filter_dets(raw, settings.min_confidence, settings.nms_iou, settings.max_detections)
        return [Detection(x_min=int(d.x0), y_min=int(d.y0), x_max=int(d.x1), y_max=int(d.y1),
                          x_min_normalized=d.x0 / w, y_min_normalized=d.y0 / h,
                          x_max_normalized=d.x1 / w, y_max_normalized=d.y1 / h,
                          confidence=d.score, class_name=d.label) for d in dets]

    async def _grab(self, camera_name: Optional[str]) -> ViamImage:
        cam = self._camera(camera_name)
        images, _ = await cam.get_images()
        if not images:
            raise ValueError(f"camera {camera_name!r} returned no images")
        for img in images:
            if img.mime_type != "image/vnd.viam.dep":
                return img
        raise ValueError(f"camera {camera_name!r} returned only depth images")

    async def get_detections(self, image: ViamImage, *, extra=None, timeout=None) -> List[Detection]:
        return await asyncio.to_thread(self._detect, image, extra)

    async def get_detections_from_camera(self, camera_name: str, *, extra=None, timeout=None) -> List[Detection]:
        self._camera(camera_name)  # fail on a bad name before grabbing
        return await self.get_detections(await self._grab(camera_name), extra=extra)

    async def capture_all_from_camera(self, camera_name: str, return_image: bool = False, return_classifications: bool = False,
                                      return_detections: bool = False, return_object_point_clouds: bool = False,
                                      return_detections_3d: bool = False, *, extra=None, timeout=None) -> CaptureAllResult:
        if return_classifications or return_object_point_clouds or return_detections_3d:
            raise NotImplementedError("owl-vision returns detections only")
        img = await self._grab(camera_name)
        dets = await self.get_detections(img, extra=extra) if return_detections else None
        return CaptureAllResult(image=img if return_image else None, detections=dets)

    async def get_classifications(self, image: ViamImage, count: int, *, extra=None, timeout=None) -> List[Classification]:
        raise NotImplementedError("owl-vision returns detections; use get_detections")

    async def get_classifications_from_camera(self, camera_name: str, count: int, *, extra=None, timeout=None) -> List[Classification]:
        raise NotImplementedError("owl-vision returns detections; use get_detections_from_camera")

    async def get_detections_3d(self, camera_name: str, *, extra=None, timeout=None):
        raise NotImplementedError("owl-vision has no 3D detections")

    async def get_object_point_clouds(self, camera_name: str, *, extra=None, timeout=None) -> List[PointCloudObject]:
        raise NotImplementedError("owl-vision has no point clouds")

    async def get_properties(self, *, extra=None, timeout=None) -> Vision.Properties:
        return Vision.Properties(classifications_supported=False, detections_supported=True,
                                 object_point_clouds_supported=False)

    async def do_command(self, command: Mapping[str, ValueTypes], *, timeout=None, **kwargs) -> Mapping[str, ValueTypes]:
        if "status" in command:
            with self._lock:
                return {"model": self._model, "state": self._state, "error": self._error,
                        "labels": list(self.settings.labels), "last_read_ms": self.last_ms}
        raise NotImplementedError(f"unknown command {list(command)}")
