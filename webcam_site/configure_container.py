"""Configure the running Cerra container; credentials stay in memory and stdin."""
import argparse
import base64
import getpass
import json
import mimetypes
from pathlib import Path
import time
from urllib import error, request
from zipfile import ZipFile

BASE = 'https://test.sites.cerra.cloud'


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, 'Unexpected container redirect', headers, fp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gemma-bundle', type=Path)
    parser.add_argument('--configure-yolo', action='store_true')
    parser.add_argument('--yolo-url')
    parser.add_argument('--yolo-batch', type=int, default=1)
    parser.add_argument('--probe-image', type=Path)
    parser.add_argument('--capture-smoke', metavar='CAMERA_KEY')
    parser.add_argument('--run', nargs='+', metavar='CAMERA_KEY')
    parser.add_argument('--seconds', type=int, default=30)
    args = parser.parse_args()
    token = getpass.getpass('Cerra site deploy token (hidden): ')
    secrets = [token]

    def call(path, body=None):
        req = request.Request(BASE + path,
            data=None if body is None else json.dumps({'auth': {'site_token': token}, 'payload': body}).encode(),
            headers={'Content-Type': 'application/json',
                     'Origin': BASE,
                     'User-Agent': 'mdot-traffic-analysis/1.0'})
        try:
            with request.build_opener(NoRedirect()).open(req, timeout=180) as response:
                value = json.load(response)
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
        return value

    def show(value):
        text = json.dumps(value, indent=2)
        for secret in secrets:
            if secret:
                text = text.replace(secret, '[REDACTED]')
        print(text, flush=True)

    fields = {}
    if args.gemma_bundle:
        with ZipFile(args.gemma_bundle) as bundle:
            matches = [name for name in bundle.namelist() if name.endswith('/access.json') or name == 'access.json']
            if len(matches) != 1:
                raise SystemExit('Expected one access.json inside the bundle')
            access = json.loads(bundle.read(matches[0]))
        if access['base_url'].rstrip('/') != 'https://gemma.cerra.cloud/v1' or access['model'] != 'gemma4-12b':
            raise SystemExit('Unexpected model endpoint in access bundle')
        secrets.append(access['api_key'])
        fields.update(gemma_key=access['api_key'], gemma_base_url=access['base_url'], gemma_model=access['model'])
    if args.configure_yolo:
        if not args.yolo_url:
            raise SystemExit('--configure-yolo requires the endpoint URL confirmed by Bo')
        key = getpass.getpass('YOLO endpoint key (hidden): ')
        secrets.append(key)
        fields.update(yolo_key=key, yolo_url=args.yolo_url, yolo_protocol='mdot-yolo-v1', yolo_batch=args.yolo_batch)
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
