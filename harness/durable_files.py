"""Whole-file publication for game sessions. Temporary files stay on the same volume."""
from pathlib import Path
import os
import stat
import tempfile
import time
from hashlib import sha256


def save_text(path: Path, text: str) -> None:
    if path.is_symlink():
        path = path.resolve()
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.save-', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def archive_reply(trace: Path, text: str) -> Path:
    """Keep the exact response independently of parsing, scoring and rollback."""
    folder = trace.with_suffix(".replies")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = sha256(text.encode()).hexdigest()
    path = folder / f"{time.time_ns()}-{digest}.txt"
    save_text(path, text)
    return path


def export_document(source: Path, html: str) -> Path:
    """Publish beside the media without replacing a game or an earlier export."""
    raw = html.encode()
    digest = sha256(raw).hexdigest()[:16]
    path = source.with_name(f"{source.stem}.recovered-{digest}.html")
    with tempfile.NamedTemporaryFile(dir=source.parent, prefix=".recover-") as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
                raise FileExistsError(f"Keep the existing file safe. Choose another name for {path}.")
    return path
