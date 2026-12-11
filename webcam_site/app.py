import base64
import mimetypes
import json
import os
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

# Local checkout keeps the shared CPU pipeline beside webcam_site; packaged
# Cerra source puts that package beside app.py instead.
PROJECT = Path(__file__).resolve().parent.parent
if (PROJECT / 'traffic_analysis').is_dir():
    sys.path.insert(0, str(PROJECT))
from backend import Backend, Busy, NotReady, authorize_site_token
from traffic_analysis.multicam.remote import RemoteServiceError


PUBLIC = (Path(__file__).parent / "public").resolve()
BLOCK_SIZE = 64 * 1024
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("text/csv", ".csv")


def byte_range(header, size):
    """Return inclusive bounds for a single HTTP byte range."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip(), flags=re.ASCII)
    if not match or size == 0:
        raise ValueError("Invalid range")
    first, last = match.groups()
    if not first:
        if not last or int(last) == 0:
            raise ValueError("Empty suffix")
        return max(0, size - int(last)), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start > end:
        raise ValueError("Range outside file")
    return start, end


class SiteHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path.startswith('/api/'):
            self.serve_api(include_body=True)
        else:
            self.serve_file(include_body=True)

    def do_HEAD(self):
        if urlsplit(self.path).path.startswith('/api/'):
            self.serve_api(include_body=False)
        else:
            self.serve_file(include_body=False)

    def json_response(self, status, value, include_body=True):
        data = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if include_body:
            self.wfile.write(data)

    def serve_api(self, include_body=True):
        path = urlsplit(self.path).path
        if path == '/api/health':
            self.json_response(200, {'ok': True, 'runtime': 'cpu_remote_inference'}, include_body)
        elif path == '/api/status':
            self.json_response(200, self.server.backend.status(), include_body)
        elif match := re.fullmatch(r'/api/camera-snapshot/([a-z0-9_]+)', path):
            try:
                jpeg, snapshot = self.server.backend.snapshots.get(match[1])
            except KeyError:
                self.json_response(404, {'error': 'Unknown camera'}, include_body)
                return
            # Cerra filters custom response headers. Deliver the receipt with the image.
            since = parse_qs(urlsplit(self.path).query).get('since', [None])[0]
            snapshot['image_base64'] = (base64.b64encode(jpeg).decode('ascii')
                                        if jpeg and since != snapshot['received_at'] else None)
            self.json_response(200, snapshot, include_body)
        elif match := re.fullmatch(r'/api/live-preview/(job-[0-9a-f-]{36})/([a-z0-9_]+)\.jpg', path):
            data = self.server.backend.preview(*match.groups())
            if data is None:
                self.json_response(404, {'error': 'No analyzed frame available'}, include_body)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            if include_body:
                self.wfile.write(data)
        else:
            self.json_response(404, {'error': 'Route not found'}, include_body)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ('/api/admin/configure', '/api/admin/probe-gemma', '/api/admin/runs', '/api/admin/cancel',
                        '/api/live/continue'):
            self.json_response(404, {'error': 'Route not found'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            limit = 256 if path == '/api/live/continue' else 8 * 1024 * 1024
            if not 0 < length <= limit or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid JSON request size or content type')
            envelope = json.loads(self.rfile.read(length))
            if not isinstance(envelope, dict):
                raise ValueError('Expected a JSON object')
            if path == '/api/live/continue':
                origin = self.headers.get('Origin', '')
                host = self.headers.get('Host', '')
                local_origin = (re.fullmatch(r'(localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?', host)
                                and origin == 'http://' + host)
                if origin != 'https://test.sites.cerra.cloud' and not local_origin:
                    self.json_response(403, {'error': 'Open the camera workspace to continue this round'})
                    return
                if set(envelope) != {'job_id'} or not isinstance(envelope['job_id'], str) or not re.fullmatch(
                        r'job-[0-9a-f-]{36}', envelope['job_id']):
                    raise ValueError('Expected a live round ID')
                self.json_response(202, self.server.backend.continue_live(envelope['job_id']))
                return
            # Cerra's content gateway strips caller-supplied auth headers.
            # Keep authentication in this HTTPS JSON envelope, in memory only;
            # the same control-plane scope check still authorizes every operation.
            auth = envelope.get('auth', {})
            control_token = auth.get('site_token') if isinstance(auth, dict) else None
            credential = 'Bearer ' + control_token if isinstance(control_token, str) else None
            if not authorize_site_token(credential):
                self.json_response(403, {'error': 'A deploy-scoped token for this Cerra site is required'})
                return
            body = envelope.get('payload')
            if not isinstance(body, dict) or set(envelope) != {'auth', 'payload'}:
                raise ValueError('Expected an authenticated JSON payload')
            if path == '/api/admin/configure':
                result = self.server.backend.configure(body)
            elif path == '/api/admin/probe-gemma':
                if set(body) - {'image_base64', 'mime_type'}:
                    raise ValueError('Unsupported probe fields')
                result = self.server.backend.probe_gemma(**body)
            elif path == '/api/admin/runs':
                result = self.server.backend.start(body)
            else:
                if set(body) - {'job_id'}:
                    raise ValueError('Unsupported cancel fields')
                result = self.server.backend.stop(body.get('job_id'))
            self.json_response(202 if path == '/api/admin/runs' else 200, result)
        except NotReady as exc:
            self.json_response(503, {'error': str(exc)})
        except Busy as exc:
            self.json_response(409, {'error': str(exc)})
        except RemoteServiceError as exc:
            self.json_response(502, {'error': str(exc)})
        except (ValueError, TypeError):
            self.json_response(400, {'error': 'Invalid request; check the documented fields and limits'})
        except Exception:
            self.json_response(500, {'error': 'Container operation failed'})

    def serve_file(self, include_body):
        try:
            url_path = unquote(urlsplit(self.path).path).lstrip("/")
            path = PUBLIC / url_path
            if path.is_dir():
                path = path / "index.html"
            path = path.resolve()
            if not path.is_relative_to(PUBLIC) or not path.is_file():
                raise FileNotFoundError
            source = path.open("rb")
        except (OSError, RuntimeError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        with source:
            size = os.fstat(source.fileno()).st_size
            start, end = 0, size - 1
            partial = path.suffix.lower() == ".mp4" and "Range" in self.headers
            if partial:
                try:
                    start, end = byte_range(self.headers["Range"], size)
                except ValueError:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

            self.send_response(HTTPStatus.PARTIAL_CONTENT if partial else HTTPStatus.OK)
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            if path.suffix.lower() == ".mp4":
                self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()

            if include_body:
                source.seek(start)
                remaining = end - start + 1
                try:
                    while remaining:
                        block = source.read(min(BLOCK_SIZE, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # A browser can cancel one video range and request another.


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8080"))
    with ThreadingHTTPServer(("0.0.0.0", port), SiteHandler) as server:
        server.backend = Backend()
        server.serve_forever()
