"""Publish cached media without changing old hard links or following output symlinks."""
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


def copy_cached_media(source: Path, target: Path) -> None:
    with NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
