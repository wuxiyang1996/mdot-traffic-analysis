"""Container orchestration with private controls and public, credential-free status."""
from dataclasses import replace
import base64
import copy
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import uuid

from traffic_analysis.chart_stream import utc
from traffic_analysis.multicam.common import save_json
from traffic_analysis.multicam.remote import (
    DEFAULT_GEMMA_MODEL, YOLO_ENDPOINT, YOLO_PROTOCOL, GemmaClient, ModelSettings, RemoteServiceError,
)
from traffic_analysis.multicam.remote_worker import Cancelled, capture_probe, run

SITE_ID = 'e113fb69-67ee-47df-9fc9-01543252c17e'
CAMERAS_FILE = Path(__file__).resolve().parent / 'traffic_analysis/multicam/cameras.json'
if not CAMERAS_FILE.exists():
    CAMERAS_FILE = Path(__file__).resolve().parent.parent / 'traffic_analysis/multicam/cameras.json'


class NotReady(ValueError):
    pass


class Busy(ValueError):
    pass


def authorize_site_token(header):
    """Validate management scope with Cerra; never trust client identity headers."""
    if not isinstance(header, str) or not header.startswith('Bearer '):
        logging.warning('Application control check: bearer header missing')
        return False
    token = header[7:]
    if not re.fullmatch(r'cerra_[A-Za-z0-9_-]{16,256}', token):
        logging.warning('Application control check: credential format invalid')
        return False
    # The documented curl transport keeps the credential on stdin, not argv.
    config = 'header = "Authorization: Bearer ' + token + '"\n'
    try:
        completed = subprocess.run([
            'curl', '--silent', '--show-error', '--max-time', '15', '--config', '-',
            '--write-out', '\n%{http_code}', 'https://sites.cerra.cloud/api/v1',
        ], input=config, capture_output=True, text=True, timeout=20)
        if completed.returncode:
            logging.warning('Application control check: control-plane transport exit %s', completed.returncode)
            return False
        raw, code = completed.stdout.rsplit('\n', 1)
        if code != '200':
            logging.warning('Application control check: control-plane HTTP %s', code)
            return False
        session = json.loads(raw)['data']['session']
        allowed = (session.get('authenticated') is True and session.get('siteId') == SITE_ID
                   and 'deploy' in session.get('scopes', []))
        if not allowed:
            logging.warning('Application control check: authenticated=%s site_match=%s deploy_scope=%s',
                            session.get('authenticated') is True, session.get('siteId') == SITE_ID,
                            'deploy' in session.get('scopes', []))
        return allowed
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        logging.warning('Application control check: control-plane validation unavailable')
        return False


class Backend:
    def __init__(self, data_dir=None):
        self.root = Path(data_dir or os.environ.get('DATA_DIR', '/data')) / 'traffic'
        self.jobs_dir = self.root / 'jobs'
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.cameras = json.loads(CAMERAS_FILE.read_text())['cameras']
        self.lock = threading.RLock()
        self.thread = None
        self.cancel = threading.Event()
        self.probing = False
        self.settings = ModelSettings(
            gemma_key=os.environ.get('GEMMA_API_KEY', ''),
            gemma_model=os.environ.get('GEMMA_MODEL', DEFAULT_GEMMA_MODEL),
            yolo_key=os.environ.get('YOLO_API_KEY', ''),
            yolo_url=os.environ.get('YOLO_ENDPOINT', YOLO_ENDPOINT),
            yolo_protocol=os.environ.get('YOLO_PROTOCOL', YOLO_PROTOCOL),
            yolo_batch=int(os.environ.get('YOLO_BATCH_SIZE', '1')),
            yolo_transport=os.environ.get('YOLO_TRANSPORT', 'png'),
        ).validate()
        self.probes = {}
        self.job = None
        self.started_at = utc()
        self._recover()

    def _recover(self):
        saved = sorted(self.jobs_dir.glob('job-*/state.json'), key=lambda path: path.stat().st_mtime, reverse=True)
        if saved:
            try:
                self.job = json.loads(saved[0].read_text())
                if self.job.get('state') == 'running':
                    self.job.update(state='interrupted', error='Container restarted before this run completed')
                    save_json(saved[0], self.job)
            except (ValueError, OSError):
                self.job = None

    def status(self):
        with self.lock:
            missing = self.settings.missing()
            return {
                'schema_version': 1, 'started_at': self.started_at, 'runtime': 'cpu_remote_inference',
                'analysis_state': ('running' if self.thread and self.thread.is_alive()
                                   else 'waiting_for_services' if missing else 'ready_for_bounded_run'),
                'missing': missing,
                'integrations': {
                    'gemma': {'configured': bool(self.settings.gemma_key), 'model': self.settings.gemma_model,
                              'verified': self.probes.get('gemma', {}).get('ok', False),
                              'image_verified': self.probes.get('gemma', {}).get('image_verified', False)},
                    'yolo': {'configured': not self.settings.missing(False), 'model': 'yolo11s',
                             'protocol': self.settings.yolo_protocol or None, 'transport': self.settings.yolo_transport,
                             'verified': self.probes.get('yolo', {}).get('ok', False)},
                },
                'credential_persistence': 'environment_or_memory_only',
                'gpu_memory_gib': None,
                'gpu_memory_note': 'Host-service GPU metrics are not available inside this container',
                'pilot_cameras': [{'key': c['key'], 'id': c['id'], 'kind': c['kind'],
                                   'enabled': c.get('live_enabled', True)} for c in self.cameras],
                'job': copy.deepcopy(self.job),
            }

    def configure(self, fields):
        permitted = {'gemma_key', 'gemma_base_url', 'gemma_model', 'yolo_key', 'yolo_url',
                     'yolo_protocol', 'yolo_batch', 'yolo_transport'}
        if not fields or set(fields) - permitted:
            raise ValueError('Unsupported or empty model configuration')
        with self.lock:
            if self.probing or (self.thread and self.thread.is_alive()):
                raise Busy('Wait for the current probe or run before changing model configuration')
            updated = replace(self.settings, **fields).validate()
            for field in fields:
                if getattr(updated, field) != getattr(self.settings, field):
                    service = field.split('_', 1)[0]
                    self.probes.pop(service, None)
            self.settings = updated
        return self.status()

    def probe_gemma(self, image_base64=None, mime_type='image/jpeg'):
        with self.lock:
            if self.probing or (self.thread and self.thread.is_alive()):
                raise Busy('Wait for the current run or probe')
            self.probing = True
            settings = replace(self.settings)
        try:
            client = GemmaClient(settings)
            result = {'ok': True, 'usage': client.usage(), 'checked_at': utc(), 'image_verified': False}
            if image_base64 is not None:
                if not isinstance(image_base64, str) or len(image_base64) > 6 * 1024 * 1024:
                    raise ValueError('Probe image is too large')
                try:
                    image = base64.b64decode(image_base64, validate=True)
                except ValueError:
                    raise ValueError('Invalid probe image encoding') from None
                result['classification'] = client.classify(image, mime_type)
                result['image_verified'] = True
            with self.lock:
                self.probes['gemma'] = result
            return result
        except (RemoteServiceError, ValueError):
            with self.lock:
                self.probes['gemma'] = {'ok': False, 'checked_at': utc()}
            raise
        finally:
            with self.lock:
                self.probing = False

    def start(self, fields):
        if set(fields) - {'mode', 'cameras', 'seconds'}:
            raise ValueError('Unsupported run option')
        mode = fields.get('mode', 'analysis')
        seconds = fields.get('seconds', 30)
        if mode not in ('analysis', 'capture_probe') or type(seconds) is not int or not 10 <= seconds <= 60:
            raise ValueError('Runs must be analysis or capture_probe, for 10–60 seconds')
        keys = fields.get('cameras')
        if keys is None:
            keys = [c['key'] for c in self.cameras if c.get('live_enabled', True)]
        enabled = {c['key']: c for c in self.cameras if c.get('live_enabled', True)}
        if (not isinstance(keys, list) or not 1 <= len(keys) <= 5 or
                any(not isinstance(key, str) or key not in enabled for key in keys) or len(set(keys)) != len(keys)):
            raise ValueError('Select unique, enabled pilot camera keys')
        if mode == 'capture_probe' and (len(keys) != 1 or seconds > 15):
            raise ValueError('Capture probes use one camera for at most 15 seconds')
        cameras = [enabled[key] for key in keys]
        with self.lock:
            if self.probing or (self.thread and self.thread.is_alive()):
                raise Busy('One run or probe is allowed at a time')
            settings = replace(self.settings)
            if mode == 'analysis' and settings.missing(any(c['kind'] == 'freeway' for c in cameras)):
                raise NotReady('Required model services are not configured; no analysis was started')
            self._prune()
            ident = 'job-' + str(uuid.uuid4())
            out = self.jobs_dir / ident
            out.mkdir()
            self.cancel = threading.Event()
            self.job = {'id': ident, 'state': 'running', 'mode': mode, 'started_at': utc(),
                        'camera_keys': keys, 'requested_seconds': seconds, 'result': None, 'error': None}
            save_json(out / 'state.json', self.job)
            self.thread = threading.Thread(target=self._work, args=(mode, cameras, seconds, out, settings), daemon=True)
            self.thread.start()
            return copy.deepcopy(self.job)

    def _prune(self):
        # Keep the last four owned jobs plus the new run. Never touch other /data files.
        jobs = sorted((p for p in self.jobs_dir.glob('job-*') if p.is_dir() and
                       re.fullmatch(r'job-[a-f0-9-]{36}', p.name)), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in jobs[4:]:
            shutil.rmtree(old)

    def _work(self, mode, cameras, seconds, out, settings):
        def publish(result):
            with self.lock:
                self.job['result'] = result
                save_json(out / 'state.json', self.job)
        try:
            if mode == 'capture_probe':
                capture_probe(cameras[0], seconds, out, self.cancel, publish)
            else:
                run(cameras, seconds, out, settings, self.cancel, publish)
                with self.lock:
                    self.probes['yolo'] = {'ok': True, 'checked_at': utc()}
            with self.lock:
                self.job.update(state='completed', finished_at=utc())
        except Cancelled:
            with self.lock:
                self.job.update(state='cancelled', error='Run cancelled; partial results are incomplete', finished_at=utc())
        except Exception as exc:
            # Some libraries include headers/URLs in their exception text. Keep raw errors private.
            safe = str(exc) if isinstance(exc, (RemoteServiceError, NotReady)) else 'Capture or processing failed; no complete result is available'
            with self.lock:
                self.job.update(state='failed', error=safe, error_type=type(exc).__name__, finished_at=utc())
        finally:
            with self.lock:
                save_json(out / 'state.json', self.job)

    def stop(self):
        with self.lock:
            self.cancel.set()
            return {'stopping': bool(self.thread and self.thread.is_alive())}
