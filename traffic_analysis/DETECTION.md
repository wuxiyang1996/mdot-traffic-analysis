# Vehicle detection at camera 403028

The detector processed 27 pilot clips on I-95 south of the interchange with I-195. It samples about 10 frames per second and produces candidate boxes for passenger cars (`car`), trucks (`truck`), buses and coaches (`bus`), and motorcycles (`motorcycle`). A vehicle may appear in many frames. Counting it requires associating its detections across frames and identifying a crossing of the counting line.

## Read the outputs

- `detections/<video-stem>.csv.gz` stores the boxes in each sampled frame. The origin is the upper left of the original image. `x1,y1` and `x2,y2` are the upper-left and lower-right pixel coordinates of the box. `score` is the model's confidence score.
- `frames/<video-stem>.csv.gz` lists every frame sent to the model, including frames with no detections. Join it to the detections by video stem and zero-based `frame_index`.
- In both tables, `pts × time_base_num / time_base_den` gives the presentation time in seconds. The first frame in each source file defines zero for `t_sec`. Sampling keeps the first decoded frame in each 0.1-second interval.
- `inference.json` records the model, parameters, environment, source video hashes, sampled frame counts and box counts by class for the full batch. Join on `clip_id` to find the source path and actual receipt time in the [archive index](../MDOT_CHART/video_index.csv).

Python's standard library can read the compressed tables with `gzip.open(path, "rt", encoding="utf-8")` and `csv.DictReader`.

## Model and viewing conditions

The pilot used Ultralytics YOLO11s with COCO-pretrained weights, a 960-pixel input long side and the original aspect ratio. The class confidence threshold was 0.10. Class-agnostic non-maximum suppression used an intersection-over-union threshold of 0.55. The NVIDIA GPU processed up to 16 frames per batch in FP16. These settings retain low-confidence detections for the tracker, which can use continuous movement on the roadway as additional evidence.

In the nighttime clips, bright headlights sometimes obscured approaching vehicles. A truck cab and trailer occasionally generated separate boxes. Text in a corner of the frame occasionally received a low-confidence truck label. Distant vehicles occupied few pixels and their predicted class could change between frames. Converting image movement to speed requires road-plane calibration.

The checkpoint is `yolo11s.pt` from the official Ultralytics v8.3.0 assets release. The verified file is 19,313,732 bytes with SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`. [Official weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) · [Model documentation](https://docs.ultralytics.com/models/yolo11/) · [Ultralytics AGPL-3.0 and enterprise licensing](https://www.ultralytics.com/license)

## Reproduce inference

Use Python 3.12 or compatible, with a hardware-appropriate build of PyTorch and torchvision. The archived run used PyTorch 2.11.0, torchvision 0.26.0, CUDA 12.8 and an NVIDIA GeForce RTX 4060 Laptop GPU. Install Ultralytics 8.3.200 and PyAV 19.0.2. OpenCV, NumPy and SciPy are used for tracking, geometry and motion detection. The bounded live capture also uses imageio-ffmpeg and the curl executable.

From the `traffic_analysis` directory, select the downloaded weights using the `MDOT_YOLO_WEIGHTS` environment variable. It applies to standalone detection and to the detector launched by `live_window.py`. For a single inference run, `infer.py --weights <path>` overrides this setting.

```powershell
$env:MDOT_YOLO_WEIGHTS = (Resolve-Path ./yolo11s.pt).Path
python infer.py
```

For a one-clip trial, use `python infer.py --clip 001 --output ./trial`. A full run replaces each clip's generated files atomically and refreshes the batch log. By default, the camera ID and the `pilot` role must both match the [archive index](../MDOT_CHART/video_index.csv). The historical method-lock file preserves the pre-disclosure hashes of the original scripts. This English edition updates manifest paths and role names. [Method lock](validation/method_lock.json)

## Nighttime headlight and body-motion candidates

`motion.py` uses the original video and `camera_403028/geometry.json`. In this fixed 640 × 480 view, it searches three scan bands at y = 270, 294 and 318 for compact pairs of bright spots moving toward the lower right. The middle band lies six pixels above the y = 300 counting line. The headlight midpoint approximates the lateral position of the vehicle front at that line. The road surface behind the headlights darkens as the vehicle covers it. This helps reject light reflected off lane markings. The geometry applies to vehicles approaching this camera at night.

The [motion-candidate table](motion/motion_crossings.csv) covers all 27 clips. The [clip 001 table](motion/motion_crossings_001.csv) contains the same results for the first clip. Each row records the source frame and PTS, crossing time, x coordinate, lane, upstream and downstream scan times and positions, paired-light strength and the proportion of the road obscured by the vehicle. The `strong` evidence tier requires vehicle-body occlusion in multiple bands. The `review` tier identifies candidates for fusion or manual assessment. In both tiers, `motion_score` measures the strength of the light-pair association. Motion candidates retain an `uncertain` class. The independent detector and tracker supply class evidence.

After parameters were developed and locked using clip 001, motion candidates were matched one-to-one with its 38 manual crossings within ±0.50 seconds and 35 pixels. Of 38 candidates, 34 matched. Of 32 strong candidates, 30 matched. All matched lanes agreed with the manual record. Multiple light sources on a long truck may generate duplicate candidates. Nearby vehicles and strong reflections can also shift the estimated position. Performance on the independent validation clip is reported in the [pilot results](README.md).

```powershell
python motion.py
```

The single-clip entry point is `candidates_for_file(path, geometry, clip_id="", previous=None, following=None)`. Passing genuinely contiguous neighboring clips supplies up to 0.6 seconds of motion evidence across a file boundary. The archived workflow uses the full 45–60-second clip to estimate the stationary road background and restarts at the break between the two acquisition sessions.
