# Model devrel:owl-vision:detector

A vision service (`rdk:service:vision`) that finds objects named by text phrases, on CPU, with no training and no API key. It runs OWLv2 or OWL-ViT B/32 on onnxruntime. Each detection is one object: `class_name` is the phrase that matched, exactly as you gave it, `confidence` is the score, and the box is in pixels of the image read.

Weights download from Hugging Face on first start into `$VIAM_MODULE_DATA/weights` (pinned revision, SHA-256 checked), for the configured model only. Check progress with `DoCommand {"status": true}`.

## Configuration

```json
{
  "name": "detector",
  "api": "rdk:service:vision",
  "model": "devrel:owl-vision:detector",
  "attributes": {
    "cameras": ["wrist-cam"],
    "labels": ["mug", "bowl", "toy car"],
    "model": "owlv2"
  }
}
```

| Attribute | Type | Default | Description |
|---|---|---|---|
| `cameras` | list of strings | required, at least one | Cameras `GetDetectionsFromCamera` and `CaptureAllFromCamera` may read. They become dependencies. The first is the default. |
| `labels` | list of strings | required, at least one | Default phrases. |
| `model` | string | `"owlv2"` | `owlv2` (best recall, about 1 s per frame) or `owlvit-b32` (about 0.1 s per frame; for close views such as the wrist camera or a crop, misses small objects). |
| `min_confidence` | number, 0 to 1 | `0.1` | Detections scoring below this are dropped. OWL scores for correct boxes run low, about 0.1 to 0.5. |
| `nms_iou` | number, 0 to 1 | `0.3` | Class-agnostic non-maximum suppression threshold. |
| `max_detections` | integer | `50` | Cap after filtering; the highest scores are kept. |

Validation errors name the attribute.

## Output

Supported calls: `GetDetections`, `GetDetectionsFromCamera`, `CaptureAllFromCamera` (image and detections), `GetProperties`. Classifications and point clouds are not implemented.

Boxes are filtered in this order:

1. Score at or above `min_confidence`.
2. Class-agnostic NMS at `nms_iou`: one box per object even when two phrases match it; the higher score stays.
3. A box that contains the centres of two or more other boxes, each scoring at least 0.8 times its own score, is dropped (a box around a group).
4. A box at least 90% of whose area lies inside another box is dropped (text or a label on an object).
5. Cap at `max_detections`.

## Phrases per call

`extra = {"labels": [...]}` replaces the configured phrases for that call only. An empty list, a string instead of a list, or blank phrases raise an error naming `labels`.

TypeScript (`VisionClient.getDetectionsFromCamera(cameraName, extra)`; the signature was checked in the `@viamrobotics/sdk` bundle in xarm6-chores, `extra` is passed through as the request's `extra` struct):

```ts
import { VisionClient } from '@viamrobotics/sdk';

const detector = new VisionClient(machine, 'detector');
const dets = await detector.getDetectionsFromCamera('wrist-cam', { labels: ['mug', 'cell phone'] });
const found = dets.map((d) => ({ name: d.className, score: d.confidence }));
```

Python:

```python
from viam.services.vision import VisionClient

detector = VisionClient.from_robot(machine, "detector")
dets = await detector.get_detections_from_camera("wrist-cam", extra={"labels": ["mug", "cell phone"]})
```

## Writing phrases

- Short nouns work best. One call can carry several phrases.
- The module wraps each phrase in the "a photo of a" template for you; write the bare noun.
- Be specific where a bare word is ambiguous: "cell phone" scored well above "phone" on the wrist frame (bare "phone" fell below 0.1).
- Phrases longer than the model's 16-token limit are truncated.

## Which model

- `owlv2`: the default. Found every object in the wrist frames and the larger objects on the table camera. About 1 s per frame on an M-series Mac at 4 threads.
- `owlvit-b32`: about 0.1 s per frame at the same settings, about 8x faster. Use it for the wrist camera or a crop where objects are large. It misses flat phones and some toys.

Call detection in an await loop, one call at a time, not on a fast timer: calls queue behind a single inference lock, so a timer faster than the model's time per frame builds a backlog of stale results.

On a shared 4-vCPU linux/amd64 GitHub runner, `owlv2` takes about 7 s per frame and `owlvit-b32` about 0.7 s. If `owlv2` is too slow on your host, use `owlvit-b32` on the wrist camera or a crop.

## Pick with `detections-to-segments`

The boxes can feed `viam:vision:detections-to-segments` to make 3D objects from the wrist RealSense. Tested on the xarm6-chores sim with 0.1.0-rc1: a mug and a phone each came back as a labelled 3D object from the wrist camera.

```json
{
  "name": "segments",
  "api": "rdk:service:vision",
  "model": "viam:vision:detections-to-segments",
  "attributes": {
    "detector_name": "detector",
    "camera_name": "wrist-cam",
    "confidence_threshold_pct": 0.1,
    "mean_k": 5,
    "sigma": 1.25
  }
}
```

- Set `confidence_threshold_pct` to 0.1 or so: its default, 0.5, drops most OWL scores (they run 0.1 to 0.5).
- `mean_k` must be above 0; 0 fails validation.
- `detections-to-segments` does not pass `extra`, so it uses the detector's configured `labels`. Configure a detector with just the phrases you want in 3D.

## DoCommand

`{"status": true}` returns:

| Field | Meaning |
|---|---|
| `model` | The configured model. |
| `state` | `downloading`, `loading`, `ready` or `failed`. |
| `error` | The failure message when `state` is `failed`, otherwise `null`. |
| `labels` | The configured phrases. |
| `last_read_ms` | How long the most recent inference took, in milliseconds, or `null`. |

Download and load run in the background on start and on reconfigure. A detection call before `ready` raises an error naming the state; it never returns an empty list instead. After a failed download the service retries on the next detection call at least 60 s later, or on any config change.

## Limits

- Tested only on rendered sim frames (Isaac Sim, the xarm6-chores station). Real photos are untested.
- Objects of about 25 px are not found. Give the service a closer view or crop with a `transform` camera.
- First start needs network access to Hugging Face.
