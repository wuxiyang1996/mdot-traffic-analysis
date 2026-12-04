# Manual review protocol

Reviewers used the original 640 × 480 MP4 footage from camera 403028 and counted vehicles on the near carriageway traveling from the upper left toward the lower right. They first watched the full clip in time order. A time series of narrow image strips around y = 300 helped locate candidate crossings. Reviewers then inspected the original frames before and after each event to identify the vehicle and read its time and position. They had no access to the model predictions during annotation.

## Counts and lanes

The reference point was the center of the lower edge of the vehicle front. Reviewers excluded headlight reflections on the pavement and vehicle shadows when locating that point. The first crossing of y = 300 counted once. An attached tractor and trailer counted as one vehicle. Vehicles already past the line in the first frame, vehicles still short of the line in the last frame, and opposing traffic were excluded.

Lane numbers increase from left to right in the image. L1 is the auxiliary lane to the left of the double solid line. L5 is next to the median. At the gate, L1 covers x in [125, 190), L2 [190, 250), L3 [250, 308), L4 [308, 365) and L5 [365, 420]. An estimated front-center point in this range receives `strict_gate = 1`. When the physical lane could be identified but the estimated center was outside an endpoint, reviewers retained the event with `strict_gate = 0`.

`x` is the observer's estimate of the horizontal coordinate in the original image. `visual_x_tolerance_px` gives the observer's plausible reading variation in pixels. It has no statistical confidence interpretation. `frame_zero_based` starts at zero and `t_sec` gives the frame's relative presentation time in the source MP4. Reviewers judged whether a vehicle crossed independently of their confidence about its type. A recognizable passenger-vehicle silhouette qualified as `car`. A visible freight body or tractor qualified as `truck`. Insufficient body detail received `uncertain`. The nighttime view provides no registration-class information.

## Transit times in the image

For three individually identifiable passenger cars, reviewers recorded the frames in which the lower front edge crossed y = 260 and y = 330. The table gives the pixel coordinates, frame numbers and presentation times at both boundaries, plus the elapsed time. Each endpoint has about two frames of reading uncertainty. These observations measure transit time in the image. The study had neither a radar reading for the same vehicle nor a surveyed distance between the two lines. [Three manual transits](manual_transits_001.csv)
