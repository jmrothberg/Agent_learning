"""Open a known Game room entry in a fresh Agent_learning terminal on macOS."""
from hashlib import sha256
from pathlib import Path
import plistlib
import re
import shlex
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
APP = Path.home() / "Applications/Agent Learning Game Room.app"
IDENTIFIER = "local.agentlearning.gameroom"
SCHEME = "agentlearning"
REGISTER = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"


def install():
    """Install once per checkout. No web server or background process is required."""
    command = shlex.join([str(ROOT / ".venv/bin/python"), str(Path(__file__).resolve()), "--open"])
    literal = command.replace("\\", "\\\\").replace('"', '\\"')
    script = f'''on open location address
        do shell script "{literal} " & quoted form of address
    end open location'''
    version = sha256((script + Path(__file__).read_text()).encode()).hexdigest()
    info = Path("Contents/Info.plist")
    APP.parent.mkdir(parents=True, exist_ok=True)
    if APP.exists():
        current = plistlib.loads((APP / info).read_bytes())
        if APP.is_symlink() or current.get("CFBundleIdentifier") != IDENTIFIER:
            raise ValueError(f"Another app already uses {APP}")
        if current.get("GameRoomVersion") == version:
            return
    with TemporaryDirectory(dir=APP.parent) as scratch:
        app = Path(scratch) / APP.name
        subprocess.run(["/usr/bin/osacompile", "-o", str(app), "-e", script], check=True)
        data = plistlib.loads((app / info).read_bytes())
        data.update(CFBundleIdentifier=IDENTIFIER, LSUIElement=True, GameRoomVersion=version,
                    CFBundleURLTypes=[dict(CFBundleURLName=IDENTIFIER, CFBundleURLSchemes=[SCHEME])])
        (app / info).write_bytes(plistlib.dumps(data))
        subprocess.run(["/usr/bin/codesign", "-fs", "-", str(app)], check=True)
        if APP.exists():
            APP.rename(Path(scratch) / "previous.app")
        app.rename(APP)
    subprocess.run([REGISTER, "-f", str(APP)], check=True)


def open_url(url):
    from game_portal import lookup
    match = re.fullmatch(SCHEME + r"://edit/([0-9a-f]{24})/?", url)
    submit = re.fullmatch(SCHEME + r"://submit/([0-9a-f]{24})/?", url)
    if submit:
        # An external web page can also invoke this scheme. The publisher
        # confirms the precise local build before it makes a public change.
        item, _ = lookup(submit[1])
        if "project" not in item:
            raise ValueError("Only batch games can be submitted")
        arguments = "scripts/submit_game.py " + submit[1]
    elif url.rstrip("/") == SCHEME + "://suite/new":
        arguments = "chat.py --suite"
    elif match:
        lookup(match[1])
        arguments = "chat.py --edit-game " + match[1]
    else:
        raise ValueError("Invalid Game room link")
    # Terminal opens a private, single-use command. No Apple Events access,
    # file paths or user instructions are accepted from the browser.
    with NamedTemporaryFile("w", prefix="Edit-game-", suffix=".command", delete=False) as f:
        f.write('#!/bin/zsh\nset -eu\n/bin/rm -f -- "$0"\n')
        f.write(f"cd {shlex.quote(str(ROOT))}\n")
        f.write(f"exec .venv/bin/python {arguments}\n")
    path = Path(f.name)
    path.chmod(0o700)
    try:
        subprocess.run(["/usr/bin/open", "-a", "Terminal", str(path)], check=True)
    except (OSError, subprocess.CalledProcessError):
        path.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        install()
    elif len(sys.argv) == 3 and sys.argv[1] == "--open":
        open_url(sys.argv[2])
    else:
        raise SystemExit("Choose Edit in Agent_learning in Game room.")
