# Commuter Face: prototype tests

Test scripts and results for **Commuter Face**, a walk-through face payment gate concept for KRL/MRT stations.
Built by team **Anak Jendral** (UNSOED) for **STACK 2026 (GDGoC ITB)**, where we reached the **semifinal**.

> **Status: semifinal prototype.** These are separate component tests run on one laptop webcam with volunteers in staged scenes.
> They are **not** a full end-to-end gate and **not** field data. Sample sizes are small, so treat every number as indicative.
> The script comments and CSV column names are in Indonesian.

## What was tested

| Folder | Question | Tool |
|---|---|---|
| `zona_gerbang/` | Who is *the* person at the gate, and when should the gate hold because a second person stands about as close? | YOLO26x person detection + gate zone |
| `detektor/` | Which face detector copes better with real conditions? | YuNet vs SCRFD |
| `arcface/` | Does face matching accept the right person and reject others? | ArcFace (InsightFace `buffalo_l`), cosine similarity |
| `antispoof/` | Does passive anti-spoofing catch a face shown on a screen or a replayed video? | [face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx) (third-party model) |
| `liveness/` | Does an active challenge (blink, turn head) catch the same attacks? | MediaPipe Face Landmarker |

## Results

### Gate zone (YOLO26x, 3 volunteers, 2130 frames)

The gate zone is a rectangle in the centre and lower part of the camera frame; the target is the person with the largest box; the gate **holds** when a second person's box is at least 60% of the target's area. **The 0.60 threshold was an initial guess and was not tuned.**

| Scenario | Frames | Frames with 2+ people in zone | Frames held | Max size ratio |
|---|---|---|---|---|
| One person | 508 | 0 | 0 | - |
| Queueing behind | 524 | 422 | 0 | 0.51 |
| Side by side | 536 | 5 | 5 | 0.86 |
| Swapping places | 562 | 107 | 88 | 1.00 |

Mean 38.4 ms per frame (p95 39.6, max 42.7) on a GTX 1070. Decisions flicker near the threshold when people swap places, so a real system would need smoothing over several frames.

### Face detectors (CPU, webcam)

| Condition | Detector | Frames | Detected | ms per frame |
|---|---|---|---|---|
| depan_jelas | YuNet | 346 | 100.0% | 4.7 |
| depan_jelas | SCRFD | 346 | 100.0% | 56.5 |
| menoleh | YuNet | 277 | 100.0% | 4.8 |
| menoleh | SCRFD | 277 | 100.0% | 59.2 |
| jauh | YuNet | 296 | 100.0% | 4.7 |
| jauh | SCRFD | 296 | 100.0% | 58.4 |
| tertutup_separuh | YuNet | 443 | 81.0% | 4.7 |
| tertutup_separuh | SCRFD | 443 | 93.5% | 57.4 |
| redup_backlight | YuNet | 428 | 8.2% | 4.7 |
| redup_backlight | SCRFD | 428 | 37.6% | 58.7 |

YuNet is far faster; SCRFD finds more faces when the face is half covered or dim. Note that YuNet/SCRFD ran on CPU while YOLO ran on a GPU, so the timings are not comparable across tools.

### ArcFace matching (threshold 0.45)

Genuine user wrongly **rejected** (frames):

| Condition | Frames | Face detected | Rejected at 0.45 |
|---|---|---|---|
| depan_jelas | 136 | 100.0% | 0.0% |
| jauh | 182 | 100.0% | 3.3% |
| menoleh | 162 | 100.0% | 1.9% |
| redup_backlight | 191 | 92.7% | 9.9% |
| tertutup_separuh | 211 | 100.0% | 3.3% |

Overall: **4.0%** of 882 genuine frames rejected.

Another person wrongly **accepted** at 0.45: **0 of 504 frames** (highest score 0.364).

A face shown on a **phone screen** accepted at 0.45:

| Condition | Frames | Face detected | Accepted at 0.45 |
|---|---|---|---|
| depan_jelas | 130 | 100.0% | 99.2% |
| jauh | 413 | 45.0% | 12.1% |
| menoleh | 189 | 88.4% | 80.4% |
| redup_backlight | 281 | 69.0% | 59.8% |
| tertutup_separuh | 115 | 100.0% | 98.3% |

ArcFace compares identity only. A photo of the right person passes it, which is why liveness checks are needed.

### Passive anti-spoofing (probability of "real" >= 0.5)

Attack frames that **passed** as real (lower is better). Frames with no detected face are not counted as passed, so low detection rates make some rows look better than they are.

Screen photo:

| Condition | Frames | Face detected | Passed as real |
|---|---|---|---|
| depan_jelas | 451 | 100.0% | 100.0% |
| jauh | 524 | 0.0% | 0.0% |
| menoleh | 469 | 91.9% | 86.8% |
| redup_backlight | 596 | 40.3% | 40.3% |
| tertutup_separuh | 521 | 96.5% | 27.1% |

Replayed video:

| Condition | Frames | Face detected | Passed as real |
|---|---|---|---|
| depan_jelas | 509 | 99.2% | 47.3% |
| jauh | 546 | 0.0% | 0.0% |
| menoleh | 514 | 82.9% | 8.6% |
| redup_backlight | 557 | 75.2% | 14.5% |
| tertutup_separuh | 546 | 48.7% | 17.9% |

For the genuine user, frames wrongly rejected at 0.5 range from 0.2% (front, clear) to 94% (far away); see `antispoof/hasil_antispoof.csv`.

### Active liveness (2 random challenges: blink, turn left, turn right; 5 s each)

| Role | Attempts | Passed | Failure reasons |
|---|---|---|---|
| asli | 2 | 2 | - |
| foto_layar_diam | 4 | 0 | wajah_hilang x2, waktu_habis_kedip x1, waktu_habis_toleh_kiri x1 |
| foto_layar_gerak | 2 | 0 | waktu_habis_toleh_kiri x1, waktu_habis_toleh_kanan x1 |
| video_ulang | 2 | 2 | - |

The genuine user passed in 6 to 9 seconds. The replayed video passed both attempts, so an active challenge alone does not stop a replay, and the screen-photo attempts failed. Only 10 attempts in total were made.

### What this means for the design

No single check was enough: face matching accepts a screen photo, passive anti-spoofing passes a frontal screen photo, and a replayed video can answer simple challenges. The concept therefore relies on layered, risk-based checks (and depth or infrared sensing as future work). This is not a complete or proven anti-spoofing solution.

## Reproduce

1. `pip install -r requirements.txt`
2. Download the models separately (they are not in this repo):
   - YOLO26x: `yolo26x.pt` from Ultralytics
   - YuNet: [`face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
   - MediaPipe: `face_landmarker.task` ([Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker))
   - Anti-spoof: clone [face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx) and copy `antispoof/uji_antispoof.py` into its folder (next to its `demo.py`); the script imports that repo's `src/` code
3. Run a script and use the keys printed in the terminal (digits choose the scenario or condition, `q` finishes). Each script writes a CSV.

## Licenses and data

- **YOLO26x (Ultralytics)** is AGPL-3.0; closed commercial use needs an Ultralytics Enterprise License.
- **InsightFace `buffalo_l`** pretrained models are for non-commercial research only.
- Anti-spoof model and code belong to their authors (see the repo above).
- No face images, videos or face embeddings are published here. The enrolled-face database (`database_wajah.npz`) is git-ignored on purpose because it is biometric data (Indonesian PDP Law No. 27/2022 treats biometrics as specific personal data).
- Volunteers took part in the staged tests.

## AI assistance

The test scripts and the analysis were written with the help of Claude (Anthropic). The team ran the experiments, reviewed the results and wrote the conclusions.
