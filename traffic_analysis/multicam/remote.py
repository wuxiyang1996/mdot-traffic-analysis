"""CPU-only clients for host-served models; no model weights or GPU dependencies."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
import json
import math
import socket
import ssl
import threading
import time
from urllib import error, parse, request

import cv2
import numpy as np

# One request at a time from this application, including probes and both models.
INFERENCE_LOCK = threading.Lock()
DEFAULT_GEMMA_MODEL = 'gemma4-12b'
GEMMA_MODELS = (DEFAULT_GEMMA_MODEL, 'gemma4-12b-bf16')
YOLO_ENDPOINT = 'https://yolo.cerra.cloud/v1/detect'
YOLO_PROTOCOL = 'mdot-yolo-v1'
YOLO_ENCODINGS = {
    'png': ('.png', 'image/png', ()),
    'jpeg90': ('.jpg', 'image/jpeg', (cv2.IMWRITE_JPEG_QUALITY, 90)),
}
VEHICLE_CLASSES = ('passenger_vehicle', 'truck', 'bus', 'motorcycle', 'uncertain')
USER_AGENT = 'mdot-traffic-analysis/1.0 (+https://test.sites.cerra.cloud/)'


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, 'Unexpected service redirect', headers, fp)


HTTP = request.build_opener(NoRedirect())


class RemoteServiceError(RuntimeError):
    """Safe error without response bodies, credentials or uploaded image data."""


def cerra_url(value):
    url = parse.urlsplit(value)
    if (url.scheme != 'https' or not url.hostname or
            not (url.hostname == 'cerra.cloud' or url.hostname.endswith('.cerra.cloud')) or
            url.username or url.password or url.port not in (None, 443) or url.query or url.fragment):
        raise ValueError('Model endpoints must be HTTPS URLs on cerra.cloud without credentials or query strings')
    return value.rstrip('/')


def request_json(url, api_key, body=None, timeout=90, attempts=3, max_retry_wait=30, wait_retry=None):
    payload = None if body is None else json.dumps(body, allow_nan=False).encode()
    for attempt in range(attempts):
        req = request.Request(url, data=payload, headers={
            'Authorization': 'Bearer ' + api_key,
            'Content-Type': 'application/json', 'User-Agent': USER_AGENT,
        })
        try:
            timeout_s = timeout() if callable(timeout) else timeout
            if timeout_s <= 0:
                raise RemoteServiceError('Service request window has ended')
            with HTTP.open(req, timeout=timeout_s) as response:
                raw = response.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise RemoteServiceError('Model response exceeds the supported size')
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise RemoteServiceError('Expected a JSON object from the service')
                return data
        except error.HTTPError as exc:
            reason = None
            if exc.code == 429:
                try:
                    info = json.loads(exc.read(4096))
                    if isinstance(info, dict):
                        detail = info.get('error') or info.get('detail') or info
                        code = detail.get('code') if isinstance(detail, dict) else detail
                        if code in ('model_busy', 'daily_quota_exceeded'):
                            reason = code
                except (OSError, ValueError, IncompleteRead):
                    pass
            exc.close()
            if exc.code in (429, 502, 503, 504) and reason != 'daily_quota_exceeded' and attempt + 1 < attempts:
                hint = exc.headers.get('Retry-After')
                try:
                    delay = float(hint) if hint is not None else 2 ** attempt
                except (TypeError, ValueError):
                    try:
                        delay = max(0, (parsedate_to_datetime(hint) - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        # Unknown retry semantics: fail instead of retrying before permitted.
                        raise RemoteServiceError('Service requested an unsupported retry delay') from None
                if math.isfinite(delay) and 0 <= delay <= max_retry_wait:
                    if wait_retry is None:
                        time.sleep(delay)
                        continue
                    if wait_retry(delay):
                        continue
            suffix = f' ({reason})' if reason else ''
            raise RemoteServiceError(f'Remote service returned HTTP {exc.code}{suffix}') from None
        except (OSError, IncompleteRead) as exc:
            cause = exc.reason if isinstance(exc, error.URLError) else exc
            if isinstance(cause, TimeoutError):
                message = 'Remote service request timed out'
            elif isinstance(cause, socket.gaierror):
                message = 'Remote service DNS lookup failed'
            elif isinstance(cause, ssl.SSLCertVerificationError):
                message = 'Remote service TLS certificate validation failed'
            elif isinstance(cause, ssl.SSLError):
                message = 'Remote service TLS handshake failed'
                if getattr(cause, 'reason', '') == 'WRONG_VERSION_NUMBER':
                    message += ' (protocol mismatch)'
            elif isinstance(cause, OSError) and cause.errno in (errno.ENOMEM, errno.EAGAIN, errno.EMFILE, errno.ENFILE):
                message = 'Container resource limit prevented the service request'
            elif isinstance(cause, IncompleteRead):
                message = 'Remote service response was truncated'
            else:
                message = 'Remote service connection failed'
            raise RemoteServiceError(message) from None
        except (ValueError, UnicodeError):
            raise RemoteServiceError('Remote service returned invalid JSON') from None
    raise RemoteServiceError('Remote service retry budget exhausted')


@dataclass(repr=False)
class ModelSettings:
    gemma_key: str = ''
    gemma_base_url: str = 'https://gemma.cerra.cloud/v1'
    gemma_model: str = DEFAULT_GEMMA_MODEL
    yolo_key: str = ''
    yolo_url: str = YOLO_ENDPOINT
    yolo_protocol: str = YOLO_PROTOCOL
    yolo_batch: int = 1
    yolo_transport: str = 'png'

    def validate(self):
        self.gemma_base_url = cerra_url(self.gemma_base_url)
        if self.gemma_base_url != 'https://gemma.cerra.cloud/v1' or self.gemma_model not in GEMMA_MODELS:
            raise ValueError('Gemma requires the Cerra endpoint and a supported 12B model alias')
        if self.yolo_url:
            self.yolo_url = cerra_url(self.yolo_url)
        if self.yolo_protocol not in ('', YOLO_PROTOCOL):
            raise ValueError('YOLO API contract is not supported; add and verify an adapter first')
        if type(self.yolo_batch) is not int or not 1 <= self.yolo_batch <= 16:
            raise ValueError('YOLO batch must be between 1 and 16')
        if not isinstance(self.yolo_transport, str) or self.yolo_transport not in YOLO_ENCODINGS:
            raise ValueError('YOLO transport must be png or jpeg90')
        for key in (self.gemma_key, self.yolo_key):
            if not isinstance(key, str) or any(c in key for c in '\r\n') or len(key) > 4096:
                raise ValueError('Invalid model credential format')
        return self

    def missing(self, include_gemma=True):
        missing = []
        if not self.yolo_url or self.yolo_protocol != YOLO_PROTOCOL:
            missing.append('yolo_endpoint')
        if not self.yolo_key:
            missing.append('yolo_key')
        if include_gemma and not self.gemma_key:
            missing.append('gemma_key')
        return missing


class GemmaClient:
    def __init__(self, settings, transport=request_json):
        self.settings = settings
        self.transport = transport

    def usage(self):
        if not self.settings.gemma_key:
            raise RemoteServiceError('Gemma credential is not configured')
        with INFERENCE_LOCK:
            data = self.transport(self.settings.gemma_base_url + '/usage', self.settings.gemma_key)
        return {key: value for key, value in data.items() if key in (
            'daily_limit', 'requests_today', 'used', 'remaining', 'reset_at', 'day', 'date', 'daily_used')}

    def classify(self, image, mime_type='image/jpeg'):
        if not self.settings.gemma_key:
            raise RemoteServiceError('Gemma credential is not configured')
        if mime_type not in ('image/jpeg', 'image/png') or not 0 < len(image) <= 4 * 1024 * 1024:
            raise ValueError('Gemma accepts one JPEG or PNG image up to 4 MiB')
        body = {
            'model': self.settings.gemma_model, 'temperature': 0, 'max_tokens': 64,
            'messages': [{'role': 'user', 'content': [
                {'type': 'text', 'text': 'Classify the main vehicle in this traffic-camera crop. '
                 'Choose passenger_vehicle, truck, bus, motorcycle, or uncertain. '
                 'Use uncertain if the crop is unclear. Return only the requested JSON.'},
                {'type': 'image_url', 'image_url': {'url': 'data:' + mime_type + ';base64,' + base64.b64encode(image).decode()}},
            ]}],
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'vehicle_class', 'schema': {'type': 'object',
                    'properties': {'vehicle': {'type': 'string', 'enum': list(VEHICLE_CLASSES)}},
                    'required': ['vehicle'], 'additionalProperties': False}}},
        }
        started = time.perf_counter()
        with INFERENCE_LOCK:
            response = self.transport(self.settings.gemma_base_url + '/chat/completions', self.settings.gemma_key, body)
        try:
            content = json.loads(response['choices'][0]['message']['content'])
            label = content['vehicle']
            if label not in VEHICLE_CLASSES:
                raise ValueError('Unknown class')
        except (KeyError, IndexError, TypeError, ValueError):
            raise RemoteServiceError('Gemma response did not match the vehicle-class schema') from None
        return {'gemma_class': label, 'response_s': time.perf_counter() - started,
                'model': self.settings.gemma_model, 'method': 'remote_json_schema',
                'accuracy_evaluated': False}


class DetectionBoxes:
    def __init__(self, rows):
        self.data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)

    def __len__(self):
        return len(self.data)


class YoloClient:
    """Client for Cerra's batched mdot-yolo-v1 detector."""
    def __init__(self, settings, transport=request_json, record_payload_bytes=None):
        self.settings = settings
        self.transport = transport
        self.record_payload_bytes = record_payload_bytes

    def predict_frames(self, frames):
        if self.settings.missing(include_gemma=False):
            raise RemoteServiceError('YOLO endpoint, key and confirmed protocol are required')
        if not 1 <= len(frames) <= self.settings.yolo_batch:
            raise ValueError('YOLO batch exceeds configured endpoint capacity')
        encoded = []
        expected = {}
        payload_bytes = 0
        extension, mime_type, options = YOLO_ENCODINGS[self.settings.yolo_transport]
        for item in frames:
            frame_id = f"{item['camera']}:{item['frame']}"
            if frame_id in expected or not math.isfinite(item['pts_s']):
                raise ValueError('Duplicate frame identity or invalid source timestamp')
            height, width = item['image'].shape[:2]
            ok, image = cv2.imencode(extension, item['image'], options)
            if not ok:
                raise ValueError('Could not encode video frame')
            payload_bytes += image.nbytes
            encoded.append({'frame_id': frame_id, 'camera_id': item['camera'], 'pts_s': item['pts_s'],
                            'mime_type': mime_type, 'image_base64': base64.b64encode(image).decode()})
            expected[frame_id] = (width, height)
        body = {'model': 'yolo11s', 'frames': encoded, 'parameters': {
            'imgsz': 640, 'rect': False, 'conf': .10, 'iou': .55, 'classes': [2, 3, 5, 7],
            'agnostic_nms': True, 'half': True, 'max_det': 120}}
        with INFERENCE_LOCK:
            response = self.transport(self.settings.yolo_url, self.settings.yolo_key, body)
        try:
            if response['model'] != 'yolo11s' or response['coordinate_space'] != 'original_pixels':
                raise ValueError('Model or coordinate system mismatch')
            found = {}
            for result in response['results']:
                ident = result['frame_id']
                if ident not in expected or ident in found or (result['width'], result['height']) != expected[ident]:
                    raise ValueError('Frame identity or size mismatch')
                width, height = expected[ident]
                rows = []
                if len(result['detections']) > 120:
                    raise ValueError('Too many detections')
                for detection in result['detections']:
                    box = detection['xyxy']
                    score, class_id = detection['confidence'], detection['class_id']
                    if len(box) != 4 or not all(math.isfinite(x) for x in [*box, score]):
                        raise ValueError('Non-finite detection')
                    if (not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height or
                            not 0 <= score <= 1 or type(class_id) is not int or class_id not in (2, 3, 5, 7)):
                        raise ValueError('Invalid detection coordinates or label')
                    rows.append([*box, score, class_id])
                found[ident] = DetectionBoxes(rows)
            if found.keys() != expected.keys():
                raise ValueError('Missing frame result')
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            raise RemoteServiceError('YOLO response did not match mdot-yolo-v1; no counts were inferred') from None
        if self.record_payload_bytes is not None:
            self.record_payload_bytes(payload_bytes)
        return [found[ident] for ident in expected]
