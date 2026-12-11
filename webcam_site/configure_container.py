"""Configure the running Cerra container; credentials stay in memory and stdin."""
import argparse
import base64
import getpass
import json
import mimetypes
from pathlib import Path
import time
from urllib import error, request
from zipfile import ZipFile, is_zipfile

BASE = 'https://test.sites.cerra.cloud'
GEMMA_MODELS = ('gemma4-12b', 'gemma4-12b-bf16')
YOLO_BASE = 'https://yolo.cerra.cloud/v1'


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, 'Unexpected container redirect', headers, fp)


def read_access(path):
    if is_zipfile(path):
        with ZipFile(path) as bundle:
            members = [member for member in bundle.infolist() if Path(member.filename).name == 'access.json'
                       and '__MACOSX' not in Path(member.filename).parts]
            if len(members) != 1 or members[0].file_size > 64 * 1024:
                raise SystemExit('Expected one access.json of up to 64 KiB in the bundle')
            data = bundle.read(members[0])
    else:
        if path.stat().st_size > 64 * 1024:
            raise SystemExit('Expected an access JSON file of up to 64 KiB')
        data = path.read_bytes()
    access = json.loads(data)
    if not isinstance(access, dict) or not isinstance(access.get('api_key'), str) or not access['api_key']:
        raise SystemExit('Expected an api_key in the access file')
    return access


def container_json(req):
    poll = req.get_method() == 'GET' and req.full_url == BASE + '/api/status'
    attempts = 3 if poll else 1
    opener = request.build_opener(NoRedirect())
    for attempt in range(attempts):
        try:
            with opener.open(req, timeout=15 if poll else 180) as response:
                return json.load(response)
        except error.HTTPError as exc:
            if exc.code not in (502, 503, 504) or attempt + 1 == attempts:
                raise
            exc.close()
        except (error.URLError, TimeoutError, ConnectionError):
            if attempt + 1 == attempts:
                raise
        time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemma-bundle', type=Path)
    parser.add_argument('--gemma-model', choices=GEMMA_MODELS,
                        help='Select a 12B alias using the existing key. Omit to keep the current selection.')
    yolo = parser.add_mutually_exclusive_group()
    yolo.add_argument('--configure-yolo', action='store_true', help='Prompt for the YOLO key')
    yolo.add_argument('--yolo-access', type=Path, help='Read the YOLO access JSON or ZIP in memory')
    parser.add_argument('--yolo-url', default=YOLO_BASE + '/detect')
    parser.add_argument('--yolo-batch', type=int, choices=range(1, 17), metavar='1..16',
                        help='Maximum images per detection request. Omit to keep the current limit.')
    parser.add_argument('--yolo-transport', choices=('png', 'jpeg90'),
                        help='Image encoding for YOLO uploads. Omit to keep the current encoding.')
    parser.add_argument('--probe-image', type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--capture-smoke', metavar='CAMERA_KEY')
    operation.add_argument('--run', nargs='+', metavar='CAMERA_KEY')
    operation.add_argument('--live', nargs='*', metavar='CAMERA_KEY',
                           help='Start live analysis. Omit camera keys to use all enabled cameras.')
    operation.add_argument('--stop-live', action='store_true', help='Stop the active live job.')
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument('--seconds', type=int, help='Live duration defaults to 120 s, analysis to 30 s.')
    duration.add_argument('--until-stopped', action='store_true', help='Run live analysis until explicitly stopped.')
    args = parser.parse_args()
    if args.until_stopped and args.live is None:
        parser.error('--until-stopped requires --live')
    if args.live is not None and args.seconds is not None and args.seconds < 1:
        parser.error('--seconds must be positive for live analysis')
    if args.seconds is None and not args.until_stopped:
        args.seconds = 120 if args.live is not None else 30
    token = getpass.getpass('Cerra site deploy token (hidden): ')
    secrets = [token]

    def call(path, body=None):
        req = request.Request(BASE + path,
            data=None if body is None else json.dumps({'auth': {'site_token': token}, 'payload': body}).encode(),
            headers={'Content-Type': 'application/json',
                     'Origin': BASE,
                     'User-Agent': 'mdot-traffic-analysis/1.0'})
        try:
            return container_json(req)
        except error.HTTPError as exc:
            detail = ''
            try:
                detail = json.loads(exc.read(4096)).get('error', '')
                if isinstance(detail, dict):
                    detail = detail.get('message', '')
                if not isinstance(detail, str):
                    detail = ''
                for secret in secrets:
                    if secret:
                        detail = detail.replace(secret, '[REDACTED]')
            except (ValueError, AttributeError):
                pass
            raise SystemExit(f'Container request failed: HTTP {exc.code} {detail[:200]}') from None
        except (error.URLError, TimeoutError, ConnectionError):
            raise SystemExit('Container connection failed or timed out. Check /api/status for the current job.') from None

    def show(value):
        text = json.dumps(value, indent=2)
        for secret in secrets:
            if secret:
                text = text.replace(secret, '[REDACTED]')
        print(text, flush=True)

    fields = {}
    if args.gemma_bundle:
        access = read_access(args.gemma_bundle)
        if access['base_url'].rstrip('/') != 'https://gemma.cerra.cloud/v1' or access['model'] not in GEMMA_MODELS:
            raise SystemExit('Unexpected model endpoint in access bundle')
        secrets.append(access['api_key'])
        fields.update(gemma_key=access['api_key'], gemma_base_url=access['base_url'])
    if args.gemma_model:
        fields['gemma_model'] = args.gemma_model
    if args.configure_yolo or args.yolo_access:
        if args.yolo_access:
            access = read_access(args.yolo_access)
            if access.get('base_url', '').rstrip('/') != YOLO_BASE or args.yolo_url != YOLO_BASE + '/detect':
                raise SystemExit('Expected the Cerra YOLO v1 endpoint for this access file')
            key = access['api_key']
        else:
            key = getpass.getpass('YOLO endpoint key (hidden): ')
        secrets.append(key)
        fields.update(yolo_key=key, yolo_url=args.yolo_url, yolo_protocol='mdot-yolo-v1')
    if args.yolo_batch is not None:
        fields['yolo_batch'] = args.yolo_batch
    if args.yolo_transport is not None:
        fields['yolo_transport'] = args.yolo_transport
    if fields:
        result = call('/api/admin/configure', fields)
        show({'analysis_state': result['analysis_state'], 'integrations': result['integrations'], 'missing': result['missing']})
    if args.gemma_bundle or args.probe_image:
        probe = {}
        if args.probe_image:
            image = args.probe_image.read_bytes()
            if len(image) > 4 * 1024 * 1024:
                raise SystemExit('Probe image exceeds 4 MiB')
            probe = {'image_base64': base64.b64encode(image).decode(),
                     'mime_type': mimetypes.guess_type(args.probe_image.name)[0]}
        show(call('/api/admin/probe-gemma', probe))
    if args.live is not None:
        payload = {'mode': 'live', 'seconds': args.seconds}
        if args.live:
            payload['cameras'] = args.live
        job = call('/api/admin/runs', payload)
        show({'started_job': job['id'], 'mode': job['mode'], 'status_url': BASE + '/api/status'})
        return
    if args.stop_live:
        job = call('/api/status').get('job') or {}
        job_id = job.get('id')
        if job.get('mode') != 'live' or job.get('state') != 'running' or not isinstance(job_id, str) or not job_id:
            raise SystemExit('No active live job to stop')
        result = call('/api/admin/cancel', {'job_id': job_id})
        show({'job_id': job_id, 'stopping': result['stopping'], 'status_url': BASE + '/api/status'})
        return
    if args.capture_smoke or args.run:
        payload = {'mode': 'capture_probe' if args.capture_smoke else 'analysis',
                   'cameras': [args.capture_smoke] if args.capture_smoke else args.run,
                   'seconds': 10 if args.capture_smoke else args.seconds}
        job = call('/api/admin/runs', payload)
        show({'started_job': job['id'], 'mode': job['mode']})
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            status = call('/api/status')
            current = status.get('job') or {}
            if current.get('id') != job['id']:
                raise SystemExit('The active job changed; inspect the container status')
            if current.get('state') != 'running':
                show(current)
                if current.get('state') != 'completed':
                    raise SystemExit('Container run did not complete successfully')
                break
            time.sleep(5)
        else:
            raise SystemExit('Run is still active; inspect /api/status before retrying')
    if not fields and not args.capture_smoke and not args.run and not args.probe_image:
        show(call('/api/status'))


if __name__ == '__main__':
    main()
