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
from traffic_analysis.multicam.live_worker import run_live

if __package__:
    from .camera_snapshots import CameraSnapshots
else:
    from camera_snapshots import CameraSnapshots

SITE_ID = 'e113fb69-67ee-47df-9fc9-01543252c17e'
LIVE_ROUND_SECONDS = 120
LIVE_OPTIONS = ('gemma_model', 'gemma_base_url', 'yolo_url', 'yolo_protocol', 'yolo_batch', 'yolo_transport')
CAMERAS_FILE = Path(__file__).resolve().parent / 'traffic_analysis/multicam/cameras.json'
if not CAMERAS_FILE.exists():
    CAMERAS_FILE = Path(__file__).resolve().parent.parent / 'traffic_analysis/multicam/cameras.json'


class NotReady(ValueError):
    pass


class Busy(ValueError):
    pass


def live_round_action(job):
    """Return the manual action supported by the latest persisted round."""
    if (not job or job.get('mode') != 'live' or job.get('requested_seconds') != LIVE_ROUND_SECONDS
            or not job.get('live_session')):
        return None
    result = job.get('result') or {}
    if job.get('state') == 'completed' and result.get('phase') == 'complete':
        return 'continue'
    if (job.get('state') != 'failed' or result.get('frames') != 0
            or result.get('phase') not in ('starting', 'live', 'complete') or result.get('analysis_performed')):
        return None
    cameras = result.get('cameras') or {}
    keys = job.get('camera_keys') or []
    if keys and all(key in cameras and cameras[key].get('sampled_frames') == 0
                    and cameras[key].get('observed_seconds') == 0 and cameras[key].get('completed_segments') == 0
                    and 'count' in cameras[key] and cameras[key]['count'] is None for key in keys):
        return 'retry'
    return None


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
        pilot = json.loads(CAMERAS_FILE.read_text())['cameras']
        self.active_cameras = {c['key']: c for c in pilot if c.get('live_enabled', True)}
        self.snapshots = CameraSnapshots(self.active_cameras)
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
        self.live_settings = None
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
                'pilot_cameras': [{'key': c['key'], 'id': c['id'], 'kind': c['kind'], 'enabled': True}
                                  for c in self.active_cameras.values()],
                'job': copy.deepcopy(self.job), 'live_round_action': live_round_action(self.job),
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

    def preview(self, job_id, camera_key):
        with self.lock:
            if (not self.job or self.job['mode'] != 'live' or self.job['id'] != job_id
                    or camera_key not in self.active_cameras or camera_key not in self.job['camera_keys']):
                return None
            path = self.jobs_dir / job_id / 'previews' / (camera_key + '.jpg')
            try:
                return path.read_bytes()
            except FileNotFoundError:
                return None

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
        seconds = fields.get('seconds', LIVE_ROUND_SECONDS if mode == 'live' else 30)
        if mode == 'live':
            if seconds is not None and (type(seconds) is not int or seconds <= 0):
                raise ValueError('Live duration must be positive seconds, or null to run until stopped')
        elif mode not in ('analysis', 'capture_probe') or type(seconds) is not int or not 10 <= seconds <= 60:
            raise ValueError('Runs must be analysis or capture_probe, for 10–60 seconds')
        enabled = self.active_cameras
        keys = fields.get('cameras')
        if keys is None:
            keys = list(enabled)
        if (not isinstance(keys, list) or not 1 <= len(keys) <= 5 or
                any(not isinstance(key, str) or key not in enabled for key in keys) or len(set(keys)) != len(keys)):
            raise ValueError('Select unique, enabled pilot camera keys')
        if mode == 'capture_probe' and (len(keys) != 1 or seconds > 15):
            raise ValueError('Capture probes use one camera for at most 15 seconds')
        with self.lock:
            return self._launch(mode, keys, seconds, replace(self.settings))

    def _launch(self, mode, keys, seconds, settings, session=None):
        """Caller holds the lock through validation, disk publication and thread startup."""
        if self.probing or (self.job and self.job.get('state') == 'running'):
            raise Busy('One run or probe is allowed at a time')
        if any(key not in self.active_cameras for key in keys):
            raise NotReady('A camera in this round is no longer enabled')
        cameras = [self.active_cameras[key] for key in keys]
        if mode in ('analysis', 'live') and settings.missing(any(c['kind'] == 'freeway' for c in cameras)):
            raise NotReady('Required model services are not configured; no analysis was started')
        self._prune()
        ident = 'job-' + str(uuid.uuid4())
        out = self.jobs_dir / ident
        out.mkdir()
        job = {'id': ident, 'state': 'running', 'mode': mode, 'started_at': utc(),
               'camera_keys': list(keys), 'requested_seconds': seconds, 'result': None, 'error': None}
        if mode == 'live' and seconds == LIVE_ROUND_SECONDS:
            job['live_session'] = session or {'id': ident, 'round': 1, 'previous_job_id': None,
                                              'prior_counts': dict.fromkeys(keys)}
            # Persist only noncredential options. Keys stay in process memory or the environment.
            save_json(out / 'live-options.json', {field: getattr(settings, field) for field in LIVE_OPTIONS})
        save_json(out / 'state.json', job)
        self.live_settings = replace(settings) if 'live_session' in job else None
        self.job = job
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self._work, args=(mode, cameras, seconds, out, settings), daemon=True)
        self.thread.start()
        return copy.deepcopy(job)

    def continue_live(self, previous_job_id):
        """Advance a completed round or retry an unobserved failed round once per request ID."""
        with self.lock:
            job = self.job or {}
            session = job.get('live_session')
            if (not isinstance(previous_job_id, str) or not session or job.get('mode') != 'live'
                    or job.get('requested_seconds') != LIVE_ROUND_SECONDS):
                raise Busy('No eligible two-minute live round is current')
            if previous_job_id == session['previous_job_id'] and job['state'] in ('running', 'completed', 'failed'):
                return copy.deepcopy(job)
            result = job.get('result') or {}
            action = live_round_action(job)
            if previous_job_id != job['id'] or action is None:
                raise Busy('This two-minute round cannot continue or retry')
            settings = self.live_settings
            if settings is not None:
                settings = replace(settings)
                # An operator can rotate or revoke keys between rounds.
                if settings.yolo_url == self.settings.yolo_url:
                    settings.yolo_key = self.settings.yolo_key
                if settings.gemma_base_url == self.settings.gemma_base_url:
                    settings.gemma_key = self.settings.gemma_key
            else:
                # Recover the original model/batching options after a restart. Credentials
                # supplied for a different endpoint must never be redirected to this round.
                try:
                    options = json.loads((self.jobs_dir / job['id'] / 'live-options.json').read_text())
                    if not isinstance(options, dict) or set(options) != set(LIVE_OPTIONS):
                        raise ValueError()
                    settings = replace(self.settings, **options).validate()
                except (ValueError, OSError, TypeError) as exc:
                    raise NotReady('Restore the original model service configuration to continue') from exc
                if (settings.yolo_url != self.settings.yolo_url
                        or settings.gemma_base_url != self.settings.gemma_base_url):
                    raise NotReady('Restore the original model endpoint configuration to continue')
            keys = job['camera_keys']
            prior_counts = dict(session['prior_counts'])
            round_number = session['round']
            if action == 'continue':
                round_number += 1
                for key in keys:
                    measured = result.get('cameras', {}).get(key, {}).get('count')
                    if type(measured) is int and measured >= 0:
                        prior_counts[key] = (prior_counts.get(key) or 0) + measured
            next_session = {'id': session['id'], 'round': round_number,
                            'previous_job_id': job['id'], 'prior_counts': prior_counts}
            return self._launch('live', keys, LIVE_ROUND_SECONDS, settings, next_session)

    def _prune(self):
        # Keep the last four owned jobs plus the new run. Never touch other /data files.
        jobs = sorted((p for p in self.jobs_dir.glob('job-*') if p.is_dir() and
                       re.fullmatch(r'job-[a-f0-9-]{36}', p.name)), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in jobs[4:]:
            shutil.rmtree(old)

    def _work(self, mode, cameras, seconds, out, settings):
        # These belong to this run even if a new round starts as this thread exits.
        job = self.job
        cancel = self.cancel
        def publish(result):
            with self.lock:
                job['result'] = result
                if mode == 'live' and result.get('frames', 0) and 'yolo' not in self.probes:
                    self.probes['yolo'] = {'ok': True, 'checked_at': utc()}
                save_json(out / 'state.json', job)
        try:
            if mode == 'capture_probe':
                capture_probe(cameras[0], seconds, out, cancel, publish)
            elif mode == 'live':
                run_live(cameras, seconds, out, settings, cancel, publish)
            else:
                run(cameras, seconds, out, settings, cancel, publish)
                with self.lock:
                    self.probes['yolo'] = {'ok': True, 'checked_at': utc()}
            outcome = {'state': 'completed'}
        except Cancelled:
            outcome = {'state': 'cancelled', 'error': 'Run cancelled; partial results are incomplete'}
        except Exception as exc:
            # Some libraries include headers/URLs in their exception text. Keep raw errors private.
            safe = str(exc) if isinstance(exc, (RemoteServiceError, NotReady)) else 'Capture or processing failed; no complete result is available'
            outcome = {'state': 'failed', 'error': safe, 'error_type': type(exc).__name__}
        with self.lock:
            if mode == 'live' and cancel.is_set():
                outcome = {'state': 'cancelled'}
            elif mode == 'live' and outcome['state'] == 'completed' and not (job.get('result') or {}).get('frames'):
                outcome = {'state': 'failed', 'error': 'No usable segment was analyzed during monitoring'}
            job.update(outcome, finished_at=utc())
            save_json(out / 'state.json', job)

    def stop(self, job_id=None):
        with self.lock:
            if job_id is not None and (not self.job or job_id != self.job['id']):
                raise Busy('The specified job is no longer current')
            self.cancel.set()
            return {'stopping': bool(self.thread and self.thread.is_alive())}
