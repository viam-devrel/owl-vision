"""OWLv2 / OWL-ViT B/32 open-vocabulary detection on CPU through onnxruntime."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Padding, Tokenizer, Truncation

from .filters import Det

QUERY_TEMPLATE = "a photo of a {}"
MAX_TOKENS = 16
MIN_SCORE = 0.01
PAD_RGB = (128, 128, 128)  # grey 0.5, as the OWLv2 processor pads


class Engine:
    def __init__(self, model: str, files: dict[str, Path]):
        self.model = model
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(files["onnx/model.onnx"]), opts, providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(files["tokenizer.json"]))
        tok.truncation = Truncation(MAX_TOKENS)  # tokenizers 1.x property API; EOS survives truncation
        tok.padding = Padding(length=MAX_TOKENS, pad_id=0)
        self._tok = tok.compile()
        cfg = json.loads(Path(files["preprocessor_config.json"]).read_text())
        self._size = cfg["size"]["height"]
        self._pad = bool(cfg.get("do_pad"))  # OWLv2 pads to a square; OWL-ViT squashes
        self._resample = {2: Image.BILINEAR, 3: Image.BICUBIC}[cfg["resample"]]
        self._mean = np.array(cfg["image_mean"], np.float32)
        self._std = np.array(cfg["image_std"], np.float32)
        self._encode = lru_cache(maxsize=32)(self._encode_uncached)

    def _encode_uncached(self, phrases: tuple[str, ...]):
        enc = self._tok.encode_batch([QUERY_TEMPLATE.format(p) for p in phrases])
        return (np.array([e.ids for e in enc], np.int64), np.array([e.attention_mask for e in enc], np.int64))

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        img = Image.fromarray(image)
        if self._pad:
            side = max(h, w)
            canvas = Image.new("RGB", (side, side), PAD_RGB)  # bottom/right padding
            canvas.paste(img, (0, 0))
            img = canvas
        arr = np.asarray(img.resize((self._size, self._size), self._resample), np.float32) / 255.0
        return ((arr - self._mean) / self._std).transpose(2, 0, 1)[None]

    def detect(self, image: np.ndarray, labels: list[str]) -> list[Det]:
        """Best-matching label per box with score > 0.01, unfiltered; boxes in source pixels."""
        image = np.asarray(Image.fromarray(image).convert("RGB"))  # gray or RGBA in, HxWx3 uint8 out
        h, w = image.shape[:2]
        ids, mask = self._encode(tuple(labels))
        logits, boxes = self._sess.run(
            ["logits", "pred_boxes"],
            {"input_ids": ids, "attention_mask": mask, "pixel_values": self._prepare(image)},
        )
        scores = 1.0 / (1.0 + np.exp(-logits[0]))
        best = scores.argmax(axis=1)
        top = scores[np.arange(len(best)), best]
        sx, sy = (max(h, w),) * 2 if self._pad else (w, h)
        out = []
        for i in np.flatnonzero(top > MIN_SCORE):
            cx, cy, bw, bh = boxes[0][i]
            x0, x1 = np.clip([(cx - bw / 2) * sx, (cx + bw / 2) * sx], 0, w)
            y0, y1 = np.clip([(cy - bh / 2) * sy, (cy + bh / 2) * sy], 0, h)
            out.append(Det(labels[best[i]], float(top[i]), float(x0), float(y0), float(x1), float(y1)))
        return out
