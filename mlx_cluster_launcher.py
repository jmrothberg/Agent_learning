"""Keep the noninteractive cluster launcher's stdin open while it runs."""

import subprocess
import sys


if __name__ == "__main__":
    with subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE) as launcher:
        raise SystemExit(launcher.wait())
