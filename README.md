# owl-vision

Open-vocabulary object detection as a Viam vision service. Give it text phrases ("mug", "toy car", "envelope") and it returns a box per matching object, on CPU, with no training. It runs [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) or [OWL-ViT B/32](https://huggingface.co/google/owlvit-base-patch32) on onnxruntime, with no PyTorch at run time.

Model: `devrel:owl-vision:detector` (API `rdk:service:vision`). Configuration, attributes and examples are in [devrel_owl-vision_detector.md](devrel_owl-vision_detector.md).

## Platforms

| Platform | Backend | Package size |
|---|---|---|
| linux/amd64 | CPU | see release assets |
| linux/arm64 | CPU | see release assets |
| darwin/arm64 | CPU | about 55 MB (146 MB unpacked) |

The package does not contain model weights. The module downloads them from Hugging Face on first start, into `$VIAM_MODULE_DATA/weights`, for the configured model only. The network is needed for that first start. `DoCommand {"status": true}` shows `downloading`, `loading`, `ready` or `failed`, and detection calls fail with an error naming the state until it is `ready`. After a failed download the service retries on the next detection call at least 60 s later, or on any config change.

## Results

Measured on rendered Isaac Sim frames of the xarm6-chores station (wrist RealSense and table camera, five scenes), with the module's defaults. Real station photos are untested.

| Model | Wrist frames | Table frames | Time per frame, M-series Mac, 4 threads | Time per frame, linux/amd64 GitHub runner (4 vCPU) |
|---|---|---|---|---|
| `owlv2` | 20/20 | 15/15 | about 1 s | about 7 s |
| `owlvit-b32` | 15/20 | 4/15 | about 0.1 s | about 0.7 s |

Counts are objects this module (ONNX, defaults) finds in the bake-off frames, judged against hand-drawn ground truth. The ONNX build matches PyTorch. The earlier PyTorch bake-off counts (17/20 and 5/15 for OWL-ViT B/32) were judged by eye at a different filter setting; with the module's default filters (NMS 0.3) B/32 finds 15/20 and 4/15. The per-frame bars the tests enforce are in `tests/fixtures/bars.json`. The linux/amd64 times come from the 0.1.0-rc1 deploy run on a shared 4-vCPU GitHub runner; a desktop CPU will be faster. The int8 exports (`model_quantized`, `model_uint8`) were tried and rejected: they lose the phone and some cubes, and are not faster on Apple silicon.

Known limits:

- Objects of about 25 px, such as the cubes on the table camera, are not found by either model. Use the wrist camera or crop the frame.
- OWL-ViT B/32 on the table camera can return one box around the whole envelope set (about 0.13) instead of single envelopes.
- OWL-ViT B/32 misses flat objects such as a phone lying on the table, and some toys.
- OWLv2 scored a bare "phone" below the 0.1 default threshold on the wrist frame; "cell phone" found it.

## Build locally

```sh
./setup.sh && ./build.sh
```

This produces `dist/main/` (executable `dist/main/main`) and `dist/archive.tar.gz`. A self-test reads an image, prints the model, phrases, number of detections and time as JSON, and exits non-zero if nothing was found:

```sh
VIAM_MODULE_DATA=.cache dist/main/main --selftest tests/fixtures/frames/phone-wrist.jpg --labels "phone,cell phone" --model owlv2
```

Set `VIAM_MODULE_DATA` for the built binary: without it the weights go to `dist/main/.cache/weights`, which `./build.sh` deletes. `pytest` and `python src/main.py` use `.cache/weights` in the checkout by default.

## Release

Push a version tag, for example `0.1.0`, or `0.1.0-rc1` for a pre-release. The workflow runs the tests, builds each platform, runs a self-test of the built binary, then uploads with the Viam CLI. The repository secrets `viam_key_id` and `viam_key_value` hold a Viam organization API key. A failed or partial publish gets a new version; do not reuse one.

## License

Copyright 2026 Viam Inc. Licensed under the Apache License 2.0; see [LICENSE](LICENSE).
