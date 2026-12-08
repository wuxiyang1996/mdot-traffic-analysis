"""Pixel-preserving evidence tools. No reference labels or model votes are accessible."""
import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Evidence:
    id: str
    path: str
    source_id: str
    time_s: float | None
    source_box: list[float]
    width: int
    height: int
    operation: str
    sha256: str


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Evidence path must be an existing file inside the asset root')
    return path


class EvidenceTools:
    def __init__(self, case, asset_root, output_dir, mode='fixed_frames', max_span=3.0):
        self.root = Path(asset_root).resolve()
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.max_span = max_span
        self.items = {}
        self.visible = []
        self.case = {k: case[k] for k in ('video', 'video_sha256', 'target_time_s', 'target_xy') if k in case}
        times = case.get('frame_times_s', [None] * len(case['images']))
        expected = case.get('image_sha256', [])
        if not 1 <= len(case['images']) <= 4 or len(times) != len(case['images']):
            raise ValueError('Supply 1-4 initial images with matching timestamps')
        for i, relative in enumerate(case['images']):
            path = safe_path(self.root, relative)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if expected and (len(expected) != len(case['images']) or digest != expected[i]):
                raise ValueError('Initial image checksum mismatch')
            pixels = cv2.imread(str(path))
            if pixels is None:
                raise ValueError(f'Cannot decode input image {i}')
            h, w = pixels.shape[:2]
            key = f'e{i}'
            self.items[key] = Evidence(key, str(path), f'initial_frame_{i}', times[i],
                                       [0, 0, w, h], w, h, 'original', digest)
            self.visible.append(key)
        self.anchor = self.visible[min(1, len(self.visible)-1)]
        self.original_ids = list(self.visible)
        self.video_verified = False

    def describe(self, visible_only=False):
        selected = self.visible if visible_only else self.items
        return [{k: v for k, v in asdict(self.items[key]).items() if k not in ('path', 'sha256')}
                for key in selected]

    def paths(self):
        return [self.items[key].path for key in self.visible]

    def _store(self, pixels, source_id, time_s, source_box, operation):
        if pixels.size == 0:
            raise ValueError('Empty image region')
        # Modest interpolation helps inspect existing pixels; this does not create detail.
        h, w = pixels.shape[:2]
        scale = min(2.0, 640 / w, 480 / h)
        if abs(scale - 1) > 0.01:
            pixels = cv2.resize(pixels, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_CUBIC)
        h, w = pixels.shape[:2]
        key = f'e{len(self.items)}'
        path = self.output / f'{key}.jpg'
        if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, 97]):
            raise IOError('Could not save evidence')
        self.items[key] = Evidence(key, str(path), source_id, time_s, source_box, w, h,
                                   operation, hashlib.sha256(path.read_bytes()).hexdigest())
        return key

    def _show(self, new_ids):
        if len(new_ids) == 4:
            self.visible = list(new_ids)
        else:
            kept = [x for x in self.visible if x != self.anchor and x not in new_ids]
            additions = [x for x in new_ids if x != self.anchor]
            self.visible = [self.anchor] + (kept + additions)[-3:]
        return self.describe(visible_only=True)

    def crop(self, evidence_id, box):
        item = self.items[evidence_id]
        if len(box) != 4 or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in box):
            raise ValueError('Box must contain four finite coordinates')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            raise ValueError('Crop coordinates must satisfy 0 <= left < right <= 1000')
        pixels = cv2.imread(item.path)
        h, w = pixels.shape[:2]
        left, top = math.floor(x1*w/1000), math.floor(y1*h/1000)
        right, bottom = math.ceil(x2*w/1000), math.ceil(y2*h/1000)
        if right-left < 12 or bottom-top < 12:
            raise ValueError('Crop is too small to supply reliable body evidence')
        sx1, sy1, sx2, sy2 = item.source_box
        mapped = [sx1+x1*(sx2-sx1)/1000, sy1+y1*(sy2-sy1)/1000,
                  sx1+x2*(sx2-sx1)/1000, sy1+y2*(sy2-sy1)/1000]
        key = self._store(pixels[top:bottom, left:right], item.source_id, item.time_s,
                          mapped, f'crop of {evidence_id}; interpolation only')
        return self._show([key])

    def brighten(self, evidence_id, gamma):
        if not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or not 0.4 <= gamma <= 1.0:
            raise ValueError('Gamma must lie between 0.4 and 1.0')
        item = self.items[evidence_id]
        lut = np.clip((np.arange(256, dtype=np.float32)/255)**gamma*255, 0, 255).astype(np.uint8)
        key = self._store(cv2.LUT(cv2.imread(item.path), lut), item.source_id,
                          item.time_s, item.source_box, f'gamma {gamma}; no recovered hidden detail')
        return self._show([key])

    def inspect_crossing(self):
        """Magnify the supplied crossing neighbourhood without inventing a track."""
        xy = self.case.get('target_xy')
        if xy is None or len(xy) != 2:
            raise ValueError('Crossing inspection requires target_xy in original image pixels')
        keys = []
        for original_id in self.original_ids:
            item = self.items[original_id]
            pixels = cv2.imread(item.path)
            h, w = pixels.shape[:2]
            x, y = xy
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError('Crossing coordinates fall outside the original image')
            # Identical scene window at every time; deliberately NOT a tracked vehicle box.
            left, top = max(0, round(x-w/4)), max(0, round(y-h/4))
            right, bottom = min(w, round(x+w/4)), min(h, round(y+h/4))
            keys.append(self._store(pixels[top:bottom, left:right], item.source_id,
                                    item.time_s, [left, top, right, bottom],
                                    'fixed crossing neighbourhood; target may enter or leave this window'))
        return self._show(keys)

    def sample_video(self, offsets):
        if self.mode != 'video_tools':
            raise ValueError('Video access is disabled in the same-frame condition')
        if len(offsets) != 4 or any(not isinstance(x, (int, float)) or not math.isfinite(x)
                                    or abs(x) > self.max_span for x in offsets):
            raise ValueError(f'Request four offsets within +/-{self.max_span} seconds')
        if len(set(offsets)) != 4 or offsets != sorted(offsets):
            raise ValueError('Offsets must be distinct and chronological')
        video = safe_path(self.root, self.case['video'])
        if not self.video_verified:
            expected = self.case.get('video_sha256')
            if not expected or hashlib.sha256(video.read_bytes()).hexdigest() != expected:
                raise ValueError('A verified source-video SHA-256 is required')
            self.video_verified = True
        cap = cv2.VideoCapture(str(video))
        keys = []
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or fps <= 0:
                raise ValueError('Could not decode source video')
            indices = [round((self.case['target_time_s'] + x)*fps) for x in offsets]
            if any(not 0 <= idx < count for idx in indices):
                raise ValueError('Requested time crosses clip boundary; adjacent clips are not enabled')
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, pixels = cap.read()
                if not ok:
                    raise ValueError('Frame decode failed')
                h, w = pixels.shape[:2]
                # Match source time identities so alternate crops cannot count as independent frames.
                source_id = f'video_frame_{idx}'
                for prior in self.items.values():
                    if prior.time_s is not None and abs(prior.time_s-idx/fps) < 0.5/fps:
                        source_id = prior.source_id
                        break
                keys.append(self._store(pixels, source_id, idx/fps, [0, 0, w, h], 'sampled original video frame'))
        finally:
            cap.release()
        return self._show(keys)

    def execute(self, action):
        kind = action['action']
        if kind == 'crop':
            if 'box_pixels' in action:
                item = self.items[action['evidence_id']]
                box = action['box_pixels']
                if len(box) != 4:
                    raise ValueError('box_pixels needs [left, top, right, bottom]')
                return self.crop(action['evidence_id'],
                                 [1000*x/s for x,s in zip(box,[item.width,item.height,item.width,item.height])])
            return self.crop(action['evidence_id'], action['box'])
        if kind == 'brighten':
            return self.brighten(action['evidence_id'], action['gamma'])
        if kind == 'inspect_crossing':
            return self.inspect_crossing()
        if kind == 'sample_video':
            return self.sample_video(action['offsets'])
        if kind == 'show':
            if action['evidence_id'] not in self.items:
                raise ValueError('Unknown evidence ID')
            return self._show([action['evidence_id']])
        raise ValueError('Unknown tool action')
