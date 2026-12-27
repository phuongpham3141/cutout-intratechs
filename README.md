# cutout-intratechs

A small on-device model that finds the main subject of a photo and separates it from the background. It is built by Intratechs for the ViCap photo and video editor, where it runs on Android and on iPhones older than iOS 17.

**Current release: `v2-preview`.** This is an interim build. Training is still running and a later version will replace it. Read "Known weaknesses" before you rely on it.

## Why this model exists

The widely used `u2netp` weights were trained on DUTS-TR, whose images come from ImageNet and are offered for non-commercial research only. `cutout-intratechs` keeps the same small U²-Net architecture but is trained from random initialisation, using only data that allows commercial use. No pre-trained weights were loaded and no other segmentation model was used as a teacher or to produce labels.

## Files

| File | What it is |
|---|---|
| `cutout-intratechs-v2-preview.onnx` | The model, float32, 4.59 MB |
| `metrics-v2-preview.json` | Every measured number, against `u2netp` (keys are in Vietnamese) |
| `MODEL_CARD.vi.md` | The original model card, in Vietnamese |
| `NOTICE` | Provenance and licences of architecture, data and tools (Vietnamese) |
| `attribution/image-credits.csv` | Author, source link and licence of each CC BY training image |
| `attribution/polyhaven-cc0-assets.csv` | The CC0 Poly Haven assets used for rendered and composited images |
| `licenses/APACHE-2.0.txt` | Licence of the U²-Net architecture definition |
| `sha256.txt` | Checksums; verify with `shasum -a 256 -c sha256.txt` |

`NOTICE` mentions a `so-sanh/` folder and a `du-lieu/` folder. They belong to the training workspace and are not part of this repository. No training image is distributed here.

## How to use it

It is a drop-in replacement for `u2netp.onnx`.

- Input `input`: float32 `[1, 3, 320, 320]`, RGB. Divide pixels by the largest value in the image, subtract `[0.485, 0.456, 0.406]`, divide by `[0.229, 0.224, 0.225]`.
- Output `mask` (output 0): float32 `[1, 1, 320, 320]`, probability after sigmoid. Threshold at 0.5.
- ONNX opset 17, standard operators only. Tested with ONNX Runtime 1.32 on CPU.
- Speed on an Apple M5 Pro, 4 CPU threads: 50.2 ms (`u2netp`: 50.5 ms).

```python
import numpy as np, onnxruntime as ort
from PIL import Image

session = ort.InferenceSession("cutout-intratechs-v2-preview.onnx")
photo = Image.open("photo.jpg").convert("RGB")
pixels = np.asarray(photo.resize((320, 320), Image.BILINEAR), dtype=np.float32)
pixels = pixels / pixels.max()
pixels = (pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
tensor = pixels.transpose(2, 0, 1)[None].astype(np.float32)
mask = session.run(["mask"], {"input": tensor})[0][0, 0]
cutout = Image.fromarray((mask > 0.5).astype(np.uint8) * 255).resize(photo.size)
photo.putalpha(cutout)
photo.save("cutout.png")
```

## Results against `u2netp`

Measured on 4,292 held-out images (3,255 real photos, 173 3D renders, 764 AI-drawn objects composited on CC0 backgrounds, 100 images with no subject).

| Metric | `u2netp` | v2-preview |
|---|---|---|
| IoU, overall | 85.48 | 87.38 |
| Boundary F-score (3 px band) | 78.68 | 78.16 |
| MAE | 5.68 | 5.00 |
| Reports a subject when there is none | 22% | 5% |
| Misses a subject that is there | 0.12% | 0.14% |
| IoU, subject smaller than 10% of the image | 84.01 | 79.92 |
| IoU, subject coloured like the background | 81.81 | 84.46 |
| IoU, people / products / food / pets | 83.5 / 84.5 / 81.7 / 83.8 | 85.7 / 88.1 / 88.0 / 83.9 |

It is ahead of `u2netp` on 48 of 69 metrics and behind on 21. The held-out set comes from the same sources as the training data, which favours this model over `u2netp`.

## Known weaknesses

- **Small subjects** (under 10% of the image): about 4 IoU points worse than `u2netp`, and it misses the subject more often (1.07% against 0.36%).
- **Busy scenes**: in our own checks on spa and product photos it tends to take neighbouring objects (a tray, a towel, sometimes a wall) along with the subject, and it can leave half-transparent patches.
- **Edges** are 0.2 to 3 points behind for people, pets, vehicles and 3D renders.
- Like `u2netp`, it picks one subject or one group, and hair, fur, glass, smoke and thin fabric stay rough. The mask is 320×320; edge quality on large photos depends on your own post-processing.

## Training data

- Open Images V7 and COCO 2017. Annotations are CC BY 4.0. Only images that Flickr still listed as CC BY 2.0, CC BY 4.0 or CC0 on 2026-12-26 were kept, checked one by one. The "main subject" labels were built by Intratechs from the per-object masks.
- 3D renders and backgrounds made from CC0 assets of [Poly Haven](https://polyhaven.com).
- Objects on transparent backgrounds drawn by an image-generation model, composited on CC0 backgrounds.
- No DUTS, DUT-OMRON, ECSSD, HKU-IS, PASCAL-S, MSRA, SOD, DIS5K or ImageNet images, for training or for measurement.

`attribution/image-credits.csv` also lists about 6,900 images added for the next training round, so it is wider than what v2-preview needs.

Training: 50 epochs × 30,000 samples, batch 32, learning rate 1e-3 → 1e-5, seed 20261226, PyTorch 2.16.

## Licence

- Architecture: U²-Net small (`u2netp`), re-implemented from [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net), Apache License 2.0. Qin et al., "U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection", Pattern Recognition 106 (2020).
- Weights: © 2026 Intratechs. A licence for the weights has not been chosen yet; until one is added to this repository, all rights are reserved.
- Keep `NOTICE` and the `attribution/` folder with the model wherever you ship it.
