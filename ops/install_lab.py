"""Install the read-only experiment monitor as a per-user macOS LaunchAgent."""

import argparse
import os
import plistlib
import shutil
import subprocess
from pathlib import Path

NAME = "local.threes.lab-dashboard"
DEST = Path.home() / "Threes-Backups" / "lab-5090"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host")
    p.add_argument("--ssh-port", type=int, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument(
        "--lan", help="optional private Wi-Fi subnet, for example 192.168.0.0/24"
    )
    a = p.parse_args()
    domain = f"gui/{os.getuid()}"
    plist = Path.home() / "Library" / "LaunchAgents" / (NAME + ".plist")
    DEST.mkdir(mode=0o700, parents=True, exist_ok=True)
    for file in ("lab_dashboard.py", "lab.html"):
        shutil.copyfile(Path(__file__).with_name(file), DEST / file)
    cmd = [
        "/usr/bin/python3",
        "-B",
        str(DEST / "lab_dashboard.py"),
        a.host,
        "--ssh-port",
        str(a.ssh_port),
        "--key",
        str(a.key.resolve(strict=True)),
    ]
    if a.lan:
        cmd.extend(["--lan", a.lan])
    opts = {
        "Label": NAME,
        "ProgramArguments": cmd,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 15,
        "StandardErrorPath": str(DEST / "dashboard.log"),
    }
    plist.parent.mkdir(exist_ok=True)
    if plist.is_file():
        subprocess.run(["launchctl", "bootout", domain, str(plist)], check=False)
    plist.write_bytes(plistlib.dumps(opts))
    subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)


if __name__ == "__main__":
    main()
