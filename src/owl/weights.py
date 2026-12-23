"""Pinned, SHA-256-checked download of the ONNX models from Hugging Face."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from huggingface_hub import hf_hub_download, try_to_load_from_cache

ATTEMPTS = 3


class WeightsError(Exception):
    pass


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    files: dict[str, str]  # path in repo -> SHA-256 hex


MODELS = {
    "owlv2": ModelSpec(
        repo="Xenova/owlv2-base-patch16-ensemble",
        revision="3e255bc9bf304b3358a8c1945c0a9514eefe7f10",
        files={
            "onnx/model.onnx": "a58f0efe148481660a0b1e4843b59cf7af52c8d2965afb6abc98a252c63552d2",
            "tokenizer.json": "bbce3185c27ac4daf41ea2dfc864785bdcd1a42815e7646324af20edd671a578",
            "preprocessor_config.json": "cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064",
        },
    ),
    "owlvit-b32": ModelSpec(
        repo="Xenova/owlvit-base-patch32",
        revision="b75f4e52949639c3bb0b96546ea4149482f6e7ef",
        files={
            "onnx/model.onnx": "38d7e8b11298ab99fc5929d785062baffca296c2bf9976b050c4fa68802c6b80",
            "tokenizer.json": "50b24e94079fb11cb1503f65fef0ed08044186a1cd118c79683991554d9a5b23",
            "preprocessor_config.json": "7f1386f6b36981b62f76447375ec20470656179fea4e47b6e22e2d896376e8ce",
        },
    ),
}


def weights_dir() -> Path:
    data = os.environ.get("VIAM_MODULE_DATA")
    if data:
        return Path(data) / "weights"
    return Path(__file__).resolve().parents[2] / ".cache" / "weights"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(model: str, cache_dir: Path, on_state: Callable[[str], None] = lambda s: None) -> dict[str, Path]:
    spec = MODELS[model]
    out: dict[str, Path] = {}
    announced = False
    for name, want in spec.files.items():
        cached = try_to_load_from_cache(
            repo_id=spec.repo, filename=name, cache_dir=cache_dir, revision=spec.revision
        )
        if isinstance(cached, str) and _sha256(Path(cached)) == want:
            out[name] = Path(cached)
            continue
        if not announced:
            on_state("downloading")
            announced = True
        reason = ""
        force = isinstance(cached, str)  # cached copy failed its hash
        for _ in range(ATTEMPTS):
            try:
                p = Path(hf_hub_download(
                    repo_id=spec.repo, filename=name, revision=spec.revision, cache_dir=cache_dir,
                    force_download=force,
                ))
            except Exception as e:  # httpx errors etc. are not OSError
                reason = f"download failed: {type(e).__name__}: {e}"
                continue
            if _sha256(p) == want:
                out[name] = p
                break
            reason = "SHA-256 mismatch"
            force = True
        else:
            raise WeightsError(f"{spec.repo}@{spec.revision[:8]} {name}: {reason} after {ATTEMPTS} attempts")
    return out
