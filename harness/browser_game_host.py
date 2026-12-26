"""Serve one browser AI game per loopback origin. Never serve a repository tree."""
import atexit
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
import sys
from pathlib import Path
import threading
from urllib.parse import quote, unquote, urlsplit

_SERVERS = {}
_LOCK = threading.Lock()
_TYPES = {'.html', '.css', '.mjs', '.js', '.json', '.wasm', '.bin', '.png', '.webp',
          '.jpg', '.jpeg', '.gif', '.svg', '.avif', '.ico', '.mp3', '.m4a', '.ogg',
          '.wav', '.mp4', '.webm', '.woff', '.woff2', '.ttf', '.glb', '.gltf', '.ktx2',
          '.onnx', '.obj', '.mtl', '.hdr', '.glsl', '.frag', '.vert', '.wgsl'}


class GameHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      '.mjs': 'text/javascript', '.wasm': 'application/wasm'}

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('X-Content-Type-Options', 'nosniff')
        super().end_headers()

    def send_head(self):
        if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        parts = unquote(urlsplit(self.path).path).strip('/').split('/')
        if parts != ['.game-room.js'] and any(not s or s.startswith('.') or '\\' in s or '\x00' in s for s in parts):
            return self.send_error(404)
        root = Path(self.directory)
        if parts[0] == '__browser_models':
            if (len(parts) != 5 or parts[2:4] != ['resolve', 'main']
                    or not parts[1].endswith('-MLC')
                    or not (parts[4] == 'ready' or Path(parts[4]).suffix in {'.json', '.bin'})):
                return self.send_error(404)
            root = Path(os.getenv('BROWSER_MODELS_DIR', '~/Browser_Models')).expanduser().resolve()
            parts = parts[1:]
        elif Path(parts[-1]).suffix.lower() not in _TYPES:
            return self.send_error(404)
        target = root.joinpath(*parts)
        if not target.is_file() or target.resolve() != target:
            return self.send_error(404)
        self.target = str(target)
        return super().send_head()

    def translate_path(self, path):
        return self.target


def webgpu_launch_args():
    """Linux Chromium requires Vulkan for browser inference on supported GPUs."""
    if not sys.platform.startswith("linux"):
        return []
    return ["--enable-features=Vulkan", "--enable-unsafe-webgpu"]


def game_url(path, *, playtest=False, gallery=False):
    path = Path(path).resolve()
    root = path.parent
    if not gallery and not (root / 'browser_ai/game_ai.mjs').is_file():
        return path.as_uri()
    with _LOCK:
        if root not in _SERVERS:
            handler = partial(GameHandler, directory=str(root))
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            threading.Thread(target=server.serve_forever, kwargs={'poll_interval':.1}, daemon=True).start()
            _SERVERS[root] = server
        port = _SERVERS[root].server_port
    suffix = '?agent_ai=offline' if playtest else ''
    return f'http://127.0.0.1:{port}/{quote(path.name)}{suffix}'


@atexit.register
def close_hosts():
    with _LOCK:
        for server in _SERVERS.values():
            server.shutdown()
            server.server_close()
        _SERVERS.clear()
