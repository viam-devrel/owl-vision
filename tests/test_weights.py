import hashlib
from pathlib import Path

import pytest

from owl import weights
from owl.weights import MODELS, ModelSpec, WeightsError, fetch, weights_dir

DATA = {"onnx/model.onnx": b"model", "tokenizer.json": b"tok", "preprocessor_config.json": b"pre"}
SPEC = ModelSpec(
    repo="o/r",
    revision="abc123",
    files={k: hashlib.sha256(v).hexdigest() for k, v in DATA.items()},
)


@pytest.fixture(autouse=True)
def spec(monkeypatch):
    monkeypatch.setitem(MODELS, "t", SPEC)


def fake_download(tmp_path, calls, content=DATA, fail=0, exc=OSError, kw=None):
    kw = [] if kw is None else kw
    def dl(repo_id, filename, revision, cache_dir, **kwargs):
        calls.append((repo_id, filename, revision))
        kw.append(kwargs)
        if len(calls) <= fail:
            raise exc("net down")
        p = Path(cache_dir) / "dl" / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content[filename])
        return str(p)

    return dl


def test_real_specs_cover_required_files():
    for m in ("owlv2", "owlvit-b32"):
        assert set(MODELS[m].files) == set(DATA)
        assert len(MODELS[m].revision) == 40


def test_fetch_calls_pinned_revision(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(weights, "hf_hub_download", fake_download(tmp_path, calls))
    out = fetch("t", tmp_path)
    assert set(out) == set(DATA) and all(p.exists() for p in out.values())
    assert len(calls) == 3 and {c[2] for c in calls} == {"abc123"}


def test_sha_mismatch_raises(tmp_path, monkeypatch):
    calls = []
    bad = {**DATA, "tokenizer.json": b"evil"}
    monkeypatch.setattr(weights, "hf_hub_download", fake_download(tmp_path, calls, bad))
    with pytest.raises(WeightsError, match="tokenizer.json"):
        fetch("t", tmp_path)
    assert [c[1] for c in calls].count("tokenizer.json") == 3


def test_retry_then_success(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(weights, "hf_hub_download", fake_download(tmp_path, calls, fail=2))
    states = []
    out = fetch("t", tmp_path, states.append)
    assert len(out) == 3 and len(calls) == 5  # 2 failures + 3 files
    assert states == ["downloading"]


def test_cached_files_not_redownloaded(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(weights, "hf_hub_download", fake_download(tmp_path, calls))
    monkeypatch.setattr(
        weights, "try_to_load_from_cache",
        lambda repo_id, filename, cache_dir, revision: str(_put(tmp_path, filename)),
    )
    states = []
    fetch("t", tmp_path, states.append)
    assert calls == [] and states == []


def _put(tmp_path, filename):
    p = tmp_path / "cached" / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(DATA[filename])
    return p


def test_weights_dir_uses_module_data(monkeypatch):
    monkeypatch.setenv("VIAM_MODULE_DATA", "/x")
    assert weights_dir() == Path("/x/weights")
    monkeypatch.delenv("VIAM_MODULE_DATA")
    assert weights_dir().parts[-2:] == (".cache", "weights")


def test_corrupt_cache_recovers_with_force_download(tmp_path, monkeypatch):
    calls, kw = [], []
    monkeypatch.setattr(weights, "hf_hub_download", fake_download(tmp_path, calls, kw=kw))

    def cached(repo_id, filename, cache_dir, revision):
        p = tmp_path / "cached" / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"corrupt" if filename == "tokenizer.json" else DATA[filename])
        return str(p)

    monkeypatch.setattr(weights, "try_to_load_from_cache", cached)
    out = fetch("t", tmp_path)
    assert len(calls) == 1 and calls[0][1] == "tokenizer.json"
    assert kw[0]["force_download"] is True
    assert out["tokenizer.json"].read_bytes() == b"tok"


def test_non_oserror_is_retried_then_weights_error(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        weights, "hf_hub_download", fake_download(tmp_path, calls, fail=99, exc=RuntimeError)
    )
    with pytest.raises(WeightsError, match="RuntimeError"):
        fetch("t", tmp_path)
    assert len(calls) == 3
