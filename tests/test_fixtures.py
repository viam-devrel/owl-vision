import json
from pathlib import Path

from PIL import Image

FIX = Path(__file__).parent / "fixtures"


def test_truth_files_valid():
    phrases = json.loads((FIX / "phrases.json").read_text())
    bars = json.loads((FIX / "bars.json").read_text())
    frames = sorted((FIX / "frames").glob("*.jpg"))
    assert len(frames) == 9
    counts = {}
    for f in frames:
        w, h = Image.open(f).size
        objs = json.loads((FIX / "truth" / f"{f.stem}.json").read_text())["objects"]
        counts[f.stem] = len(objs)
        for o in objs:
            x0, y0, x1, y1 = o["box"]
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, (f.stem, o)
        assert f.stem.rsplit("-", 1)[0] in phrases, f.stem
    for model, per_frame in bars.items():
        for stem, bar in per_frame.items():
            assert bar <= counts[stem], (model, stem, bar, counts[stem])
