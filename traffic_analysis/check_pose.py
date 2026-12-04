"""Check whether the fixed pixel gate is transferable across pilot clips."""

import av
import cv2
import numpy as np
from measure import CAMERA, ROOT, read_rows, write_rows


def background(path):
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        points = np.linspace(0, float(stream.duration * stream.time_base) - 0.7, 13)
        ims = []
        for sec in points:
            target = int(sec / stream.time_base) + (stream.start_time or 0)
            reader.seek(target, stream=stream, backward=True)
            f = next(f for f in reader.decode(stream) if f.pts >= target)
            ims.append(f.to_ndarray(format="gray"))
    return np.median(ims, axis=0).astype(np.uint8)


def check_backgrounds(ref, current):
    if ref.shape != current.shape:
        raise ValueError("Camera dimensions differ from reference")
    mask = np.zeros_like(ref)
    mask[135:432, 15:625] = 255
    pts = cv2.goodFeaturesToTrack(ref, 460, 0.012, 7, mask=mask)
    anchors = np.float32([[125, 300], [420, 300], [234, 246.5], [426, 384]])
    target, status, _ = cv2.calcOpticalFlowPyrLK(ref, current, pts, None)
    reverse, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, ref, target, None)
    valid = (
        (status[:, 0] == 1)
        & (back_ok[:, 0] == 1)
        & (np.linalg.norm(reverse - pts, axis=2)[:, 0] < 1)
    )
    src, dst = pts[valid], target[valid]
    transform, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.4
    )
    if transform is None:
        raise ValueError("No usable background transformation")
    span = np.ptp(src[inliers[:, 0] > 0, 0], axis=0)
    shifted = anchors @ transform[:, :2].T + transform[:, 2]
    max_d = float(np.linalg.norm(shifted - anchors, axis=1).max())
    passed = (
        int(inliers.sum()) >= 20 and span[0] > 220 and span[1] > 100 and max_d <= 3.0
    )
    return dict(
        matched_inliers=int(inliers.sum()),
        support_span_x=round(float(span[0]), 1),
        support_span_y=round(float(span[1]), 1),
        max_control_shift_px=round(max_d, 3),
        pose_status="ok" if passed else "review",
    )


def main():
    root = ROOT.parent / "MDOT_CHART"
    files = [r for r in read_rows(root / "video_index.csv") if r["camera_id"] == CAMERA]
    ref = background(root / files[0]["relative_file"])
    rows = []
    for file in files:
        current = background(root / file["relative_file"])
        rows.append(dict(clip_id=file["clip_id"], **check_backgrounds(ref, current)))
    write_rows(ROOT / "results" / "pose_checks.csv", rows, list(rows[0]))
    print(
        "pose pass",
        sum(r["pose_status"] == "ok" for r in rows),
        "/",
        len(rows),
        "max shift",
        max(r["max_control_shift_px"] for r in rows),
    )


if __name__ == "__main__":
    main()
