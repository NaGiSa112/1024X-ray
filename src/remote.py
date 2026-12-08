"""Run commands on the cloud box over SSH without an interactive password prompt.

    python src/remote.py "df -h"
    python src/remote.py --script "ls -la; du -sh ~/*"
    python src/remote.py --upload local.bin /root/remote.bin
    python src/remote.py --download /root/remote.bin local.bin

Why this exists.  Windows OpenSSH cannot take a password from a pipe, and
sshpass/plink are not installed here, so paramiko is used instead.  Credentials come from
environment variables rather than the command line so they never appear in a shell history or a
process list:

    $env:REMOTE_HOST / REMOTE_PORT / REMOTE_USER / REMOTE_PASS

Safety rules baked in:
  * every command is echoed before it runs, so the transcript is auditable
  * `--dry-run` prints what would be executed and connects read-only
  * deletions are never performed by this helper on its own; it only runs what it is told and
    the operator must pass an explicit command
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import paramiko

HOST = os.environ.get("REMOTE_HOST", "connect.weste.seetacloud.com")
PORT = int(os.environ.get("REMOTE_PORT", "49083"))
USER = os.environ.get("REMOTE_USER", "root")
PASS = os.environ.get("REMOTE_PASS", "")


def connect() -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=HOST, port=PORT, username=USER, password=PASS,
                   timeout=30, banner_timeout=30, auth_timeout=30)
    return client


def run(client: paramiko.SSHClient, cmd: str) -> int:
    print(f"$ {cmd}", flush=True)
    stdin, stdout, stderr = client.exec_command(cmd, timeout=300)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    if out:
        print(out.rstrip())
    if err.strip():
        print(f"[stderr] {err.rstrip()}")
    print(f"[exit {rc}]")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="*", help="command to run")
    ap.add_argument("--script", help="multi-line shell script to run")
    ap.add_argument("--upload", nargs=2, metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--download", nargs=2, metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not PASS:
        print("REMOTE_PASS is not set")
        return 2
    cmd = args.script or " ".join(args.command)
    if args.dry_run:
        print(f"would connect to {USER}@{HOST}:{PORT}")
        print(f"would run: {cmd or '(none)'}")
        return 0

    client = connect()
    try:
        if args.upload:
            local, remote = args.upload
            sftp = client.open_sftp()
            sftp.put(local, remote)
            sftp.close()
            print(f"uploaded {local} -> {remote}")
            return 0
        if args.download:
            remote, local = args.download
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            sftp = client.open_sftp()
            sftp.get(remote, local)
            sftp.close()
            print(f"downloaded {remote} -> {local}")
            return 0
        if not cmd:
            print("nothing to do")
            return 0
        return run(client, cmd)
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
