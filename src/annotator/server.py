"""Local annotation server: view images, edit YOLO boxes, save straight to disk.

    python src/annotator/server.py --port 8791
    python src/annotator/server.py --root runs/annotation/WORKSPACE --port 8791

Why a purpose-built server instead of an off-the-shelf labeler.  Three requirements drove it:

  1. The reviewer must not have to install anything -- a browser tab on 127.0.0.1 is enough.
  2. Every save must land in the same `labels/*.txt` the training pipeline reads, so there is
     no export/import step that can silently drop a fix.
  3. The lead must be able to poll progress from disk at any moment (GET /api/state) and read
     the exact boxes the human confirmed, without asking or re-deriving anything.

Safety properties that matter here:

  * the ORIGINAL prefilled labels are copied to `labels_orig/` on first save, so every human
    correction is recoverable and diffable
  * writes are atomic (temp file + replace) -- a crash mid-save cannot truncate a label file
  * class ids are validated against classes.txt before writing
  * the server refuses to leave the workspace root (path traversal guard)

Standard library only: no pip install, no CDN, works offline.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import posixpath
import shutil
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCROOT_DEFAULT = HERE.parent.parent / "runs" / "annotation" / "WORKSPACE"
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "XrayAnnotator/1.0"
    workspace: Path = DOCROOT_DEFAULT

    # ---------------------------------------------------------------- helpers
    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _safe(self, rel: str) -> Path | None:
        rel = urllib.parse.unquote(rel).lstrip("/")
        rel = posixpath.normpath(rel)
        if rel.startswith("..") or rel.startswith("/"):
            return None
        target = (self.workspace / rel).resolve()
        try:
            target.relative_to(self.workspace.resolve())
        except ValueError:
            return None
        return target

    def _classes(self) -> list[str]:
        p = self.workspace / "classes.txt"
        if p.is_file():
            return [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return ["drinkbottle", "glassbottle", "knife", "laptop",
                "metalbottle", "pressuretank", "tool", "umbrella"]

    def _done_path(self) -> Path:
        return self.workspace / "done.json"

    def _flag_path(self) -> Path:
        # "存疑" list: images the reviewer could not classify confidently.  Kept in its own
        # file so a flagged image is never counted as finished and the lead can review the
        # whole ambiguous set at once instead of interrupting the session.
        return self.workspace / "flagged.json"

    def _flags(self) -> dict:
        p = self._flag_path()
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return {}
        return {}

    def _save_flags(self, data: dict) -> None:
        p = self._flag_path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def _done(self) -> dict:
        p = self._done_path()
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                return {}
        return {}

    def _save_done(self, data: dict) -> None:
        p = self._done_path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def _read_boxes(self, name: str) -> list[dict]:
        stem = Path(name).stem
        lab = self.workspace / "labels" / f"{stem}.txt"
        out = []
        if lab.is_file():
            for line in lab.read_text(encoding="utf-8").splitlines():
                q = line.split()
                if len(q) < 5:
                    continue
                try:
                    out.append({"c": int(float(q[0])), "cx": float(q[1]),
                                "cy": float(q[2]), "w": float(q[3]), "h": float(q[4])})
                except ValueError:
                    continue
        return out

    # ---------------------------------------------------------------- GET
    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = (HERE / "index.html").read_bytes()
            self._send(200, html, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            classes = self._classes()
            done = self._done()
            flags = self._flags()
            imgs = []
            for p in sorted((self.workspace / "images").glob("*.jpg")):
                src = "test2" if p.name.startswith("t2_") else "train" if p.name.startswith("tr_") else "other"
                boxes = self._read_boxes(p.name)
                imgs.append({"name": p.name, "source": src,
                             "n_boxes": len(boxes),
                             "n_tool": sum(1 for b in boxes if b["c"] == classes.index("tool")
                                           if "tool" in classes),
                             "done": bool(done.get(p.name)),
                             "flagged": bool(flags.get(p.name)),
                             "flag_note": (flags.get(p.name) or {}).get("note", "")})
            self._json({"classes": classes, "images": imgs,
                        "progress": {"done": sum(1 for i in imgs if i["done"]),
                                     "flagged": sum(1 for i in imgs if i["flagged"]),
                                     "total": len(imgs)}})
            return
        if path.startswith("/api/labels/"):
            name = path[len("/api/labels/"):]
            self._json({"name": name, "boxes": self._read_boxes(name),
                        "classes": self._classes()})
            return
        if path.startswith("/images/"):
            # the URL already carries the "images/" segment; _safe resolves relative to the
            # workspace root, so it must be re-attached or every request resolves to the root
            target = self._safe("images/" + path[len("/images/"):])
            if target is None or not target.is_file():
                self._json({"error": "not found"}, 404)
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)
            return
        self._json({"error": "not found"}, 404)

    # ---------------------------------------------------------------- POST
    def do_POST(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._json({"error": "bad json"}, 400)
            return

        if path.startswith("/api/labels/"):
            name = path[len("/api/labels/"):]
            boxes = payload.get("boxes") or []
            classes = self._classes()
            lines, dropped = [], 0
            for b in boxes:
                try:
                    c = int(b["c"])
                    cx, cy, w, h = (float(b["cx"]), float(b["cy"]),
                                    float(b["w"]), float(b["h"]))
                except Exception:  # noqa: BLE001
                    dropped += 1
                    continue
                if not (0 <= c < len(classes)):
                    dropped += 1
                    continue
                if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
                    dropped += 1
                    continue
                lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            stem = Path(name).stem
            labels = self.workspace / "labels"
            labels.mkdir(parents=True, exist_ok=True)
            dst = labels / f"{stem}.txt"
            # keep the prefilled original once, so every human edit stays recoverable
            orig_dir = self.workspace / "labels_orig"
            orig_dir.mkdir(parents=True, exist_ok=True)
            backup = orig_dir / f"{stem}.txt"
            if dst.is_file() and not backup.is_file():
                shutil.copy2(dst, backup)
            with LOCK:
                tmp = dst.with_suffix(".tmp")
                tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                os.replace(tmp, dst)
            self._json({"ok": True, "saved": len(lines), "dropped": dropped})
            return

        if path.startswith("/api/flag/"):
            name = path[len("/api/flag/"):]
            with LOCK:
                flags = self._flags()
                if payload.get("flag"):
                    from datetime import datetime as _dt
                    flags[name] = {"note": str(payload.get("note", ""))[:300],
                                   "at": _dt.now().astimezone().isoformat(timespec="seconds")}
                else:
                    flags.pop(name, None)
                self._save_flags(flags)
            self._json({"ok": True, "flagged": bool(payload.get("flag")),
                        "total": len(flags)})
            return

        if path.startswith("/api/done/"):
            name = path[len("/api/done/"):]
            with LOCK:
                data = self._done()
                if payload.get("done"):
                    data[name] = True
                else:
                    data.pop(name, None)
                self._save_done(data)
            self._json({"ok": True})
            return

        self._json({"error": "not found"}, 404)

    def log_message(self, fmt, *args):  # quieter console
        if "/api/" in (args[0] if args else ""):
            return
        super().log_message(fmt, *args)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DOCROOT_DEFAULT))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not (root / "images").is_dir():
        print(f"workspace has no images/: {root}")
        return 1
    Handler.workspace = root
    n = len(list((root / "images").glob("*.jpg")))
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"workspace : {root}")
    print(f"images    : {n}")
    print(f"serving   : http://{args.host}:{args.port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
