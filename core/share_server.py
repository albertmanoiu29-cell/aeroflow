"""Live sharing on the local network: a small read-only web server that offers chosen files (reports, PDFs, CSVs,
images, videos) to anyone on the same network who has the link.

* Only the files you pick are reachable, under a random token: ``http://<this computer>:<port>/<token>/``.
* Read-only (GET and HEAD), no directory listing beyond the share page, nothing outside the shared list.
* Stops when you stop sharing or close the program. Nothing leaves your network.
"""

from __future__ import annotations

import html
import mimetypes
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import quote, unquote


def lan_address() -> str:
    """This computer's address on the local network (no packet is sent: a UDP socket only picks a route)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class ShareServer:
    def __init__(self, title: str = "AeroFlow Studio") -> None:
        self.title = title
        self.token = secrets.token_urlsafe(9)
        self.files: dict[str, Path] = {}          # published name -> path on disk
        self.notes = ""
        self.hits = 0
        self._srv: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.started = 0.0

    # -- content ----------------------------------------------------------------------------------------------
    def set_files(self, paths: list[Path]) -> None:
        out: dict[str, Path] = {}
        for p in paths:
            p = Path(p)
            if not p.is_file():
                continue
            name = p.name
            k = 2
            while name in out:                       # same name from two folders
                name = f"{p.stem} ({k}){p.suffix}"
                k += 1
            out[name] = p.resolve()
        self.files = out

    def index_html(self) -> str:
        rows = []
        for name, p in sorted(self.files.items(), key=lambda kv: kv[1].stat().st_mtime, reverse=True):
            size = p.stat().st_size
            when = time.strftime("%d %b %Y %H:%M", time.localtime(p.stat().st_mtime))
            rows.append(f'<tr><td><a href="{quote(name)}">{html.escape(name)}</a></td>'
                        f'<td>{_size(size)}</td><td>{when}</td></tr>')
        notes = f"<p>{html.escape(self.notes)}</p>" if self.notes else ""
        return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(self.title)}</title>
<style>body{{font-family:system-ui,Segoe UI,sans-serif;background:#0f1115;color:#e5e7eb;margin:0;padding:24px}}
h1{{font-size:20px;margin:0 0 4px}} p{{color:#9ca3af}} table{{border-collapse:collapse;width:100%;max-width:900px}}
td{{padding:10px 8px;border-bottom:1px solid #1f2937}} a{{color:#60a5fa;text-decoration:none}}
td:nth-child(2),td:nth-child(3){{color:#9ca3af;white-space:nowrap}}</style></head><body>
<h1>{html.escape(self.title)}</h1><p>Shared from AeroFlow Studio on the local network.</p>{notes}
<table>{''.join(rows) or '<tr><td>Nothing is shared at the moment.</td></tr>'}</table></body></html>"""

    # -- server -----------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._srv is not None

    def start(self, port: int = 0, host: str = "0.0.0.0") -> str:
        if self._srv is not None:
            return self.url
        share = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "AeroFlowShare/1"

            def log_message(self, *_a) -> None:  # quiet
                pass

            def _route(self) -> Optional[tuple[bytes, str] | Path]:
                path = unquote(self.path.split("?", 1)[0])
                prefix = f"/{share.token}/"
                if path == f"/{share.token}":
                    return b"", "redirect"
                if not path.startswith(prefix):
                    return None
                rest = path[len(prefix):]
                if rest in ("", "index.html"):
                    return share.index_html().encode("utf-8"), "text/html; charset=utf-8"
                return share.files.get(rest)

            def _send(self, head_only: bool) -> None:
                r = self._route()
                if r is None:
                    self.send_error(404, "Not found")
                    return
                if isinstance(r, tuple) and r[1] == "redirect":
                    self.send_response(301)
                    self.send_header("Location", f"/{share.token}/")
                    self.end_headers()
                    return
                share.hits += 1
                if isinstance(r, tuple):
                    body, ctype = r
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    if not head_only:
                        self.wfile.write(body)
                    return
                ctype = mimetypes.guess_type(r.name)[0] or "application/octet-stream"
                size = r.stat().st_size
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.end_headers()
                if head_only:
                    return
                with r.open("rb") as fh:
                    while True:
                        chunk = fh.read(1 << 16)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            return

            def do_GET(self) -> None:  # noqa: N802
                self._send(False)

            def do_HEAD(self) -> None:  # noqa: N802
                self._send(True)

        self._srv = ThreadingHTTPServer((host, port), Handler)
        self._srv.daemon_threads = True
        self._thread = threading.Thread(target=self._srv.serve_forever, name="aeroflow-share", daemon=True)
        self._thread.start()
        self.started = time.time()
        return self.url

    @property
    def port(self) -> int:
        return self._srv.server_address[1] if self._srv is not None else 0

    @property
    def url(self) -> str:
        return f"http://{lan_address()}:{self.port}/{self.token}/" if self._srv is not None else ""

    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/" if self._srv is not None else ""

    def stop(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None
            self._thread = None

    def new_token(self) -> None:
        """Invalidate the old link (anyone who had it loses access)."""
        self.token = secrets.token_urlsafe(9)


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n} B"


__all__ = ["ShareServer", "lan_address"]
