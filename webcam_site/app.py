import mimetypes
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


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
        self.serve_file(include_body=True)

    def do_HEAD(self):
        self.serve_file(include_body=False)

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
        server.serve_forever()
