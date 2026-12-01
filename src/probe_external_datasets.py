"""Fetch the three external dataset READMEs and extract download + annotation info.

    python src/probe_external_datasets.py

Why: SIXray / PIDray / OPIXray carry real annotations for the classes we are weakest on
(knife, wrench, pliers, scissors -> our `tool`).  Before committing to a multi-GB
download, confirm three things per dataset:
  1. how images are distributed (direct link? Baidu? Google Drive? OpenDataLab?)
  2. the annotation format (VOC XML / COCO json / txt)
  3. the exact class names, so the mapping to our 8 classes is explicit

raw.githubusercontent.com is blocked on this network, so READMEs are pulled through the
GitHub API (base64 content) instead.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys


REPOS = [
    ("SIXray", "MeioJane/SIXray"),
    ("OPIXray", "OPIXray-author/OPIXray"),
    ("PIDray", "lutao2021/PIDray"),
]

KEYS = ["download", "baidu", "pan.baidu", "drive.google", "annotation", "xml", "json",
        "voc", "label", "dataset", "size", "size of", "images", "class"]


def curl_json(url: str):
    try:
        out = subprocess.run(["curl.exe", "-sL", "--max-time", "30", url],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace")
        return json.loads(out.stdout)
    except Exception as exc:  # noqa: BLE001
        print(f"  !! fetch failed {url}: {type(exc).__name__}")
        return None


def main() -> int:
    for name, repo in REPOS:
        print("=" * 78)
        print(f"{name}   github.com/{repo}")
        print("=" * 78)
        meta = curl_json(f"https://api.github.com/repos/{repo}")
        if not meta:
            continue
        print(f"  描述   : {meta.get('description')}")
        print(f"  stars  : {meta.get('stargazers_count')}   fork: {meta.get('forks_count')}")
        print(f"  更新   : {meta.get('updated_at')}")

        readme = curl_json(f"https://api.github.com/repos/{repo}/readme")
        if not readme or "content" not in readme:
            print("  (no README via API)")
            continue
        try:
            text = base64.b64decode(readme["content"]).decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            print(f"  !! decode failed: {type(exc).__name__}")
            continue

        print(f"  README : {len(text)} chars")
        # pull lines that mention download / annotation / links
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        hits = [ln for ln in lines
                if any(k in ln.lower() for k in KEYS) or "http" in ln.lower()]
        print("  --- 关键行 ---")
        shown = 0
        for ln in hits:
            if shown >= 22:
                break
            if len(ln) > 220:
                ln = ln[:220] + "..."
            print(f"    {ln}")
            shown += 1
        # explicit URLs
        urls = sorted(set(re.findall(r"https?://[^\s)\]\"'>]+", text)))
        print(f"  --- 出现的链接（{len(urls)} 个，前 10）---")
        for u in urls[:10]:
            print(f"    {u}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
