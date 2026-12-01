"""Add the fork's channel rules to ultralytics' parse_model, then train/test.

    python src/patch_parse_model.py --check
    python src/patch_parse_model.py --train HR --epochs 12 --batch 6

The blocker this solves.  Fine-tuning the fork's architectures fails even when the
weights load, because ultralytics rebuilds every model from its yaml at training start:

    TypeError: list indices must be integers or slices, not list   (parse_model, c2 = ch[f])

`UpsampleAdd` takes a LIST of inputs (it concatenates two feature maps) but stock
parse_model only special-cases `Concat`, so it evaluates `ch[[1]]`.  The same applies to
LIM_DFPN/DOAM/ManyToOne.  The fork patched its own parse_model for exactly these, and the
rules are:

    UpsampleAdd   c2 = sum(ch[x] for x in f)      (concatenation, like Concat)
    LIM_DFPN      c2 = args[0]
    DOAM          c2 = args[0]
    ManyToOne     c1, c2 = ch[f], args[0]

Implementation: extract parse_model's source with ast, insert those four branches before
the `elif m is Concat:` anchor, compile, and exec into the *same* module dict.  Executing
into tasks.__dict__ matters: DetectionModel.__init__ looks up parse_model through that
dict, so the patch takes effect without redefining any classes (redefining them would
break isinstance checks held by already-imported modules).
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

BRANCHES = {
    "UpsampleAdd": "c2 = sum(ch[x] for x in f)",
    "LIM_DFPN": "c2 = args[0]",
    "DOAM": "c2 = args[0]",
    "ManyToOne": "c1, c2 = ch[f], args[0]",
}


def patch_parse_model() -> str:
    import ultralytics.nn.tasks as T

    path = Path(T.__file__)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == "parse_model"), None)
    if fn is None:
        return "parse_model not found"

    lines = src.splitlines()
    start = min([fn.lineno] + [d.lineno for d in fn.decorator_list]) - 1
    body = "\n".join(lines[start:fn.end_lineno])

    m = re.search(r"^(\s*)elif m is Concat:", body, re.M)
    if not m:
        return "anchor 'elif m is Concat:' not found"
    indent = m.group(1)

    insert = ""
    for cls, rule in BRANCHES.items():
        if cls not in T.__dict__:
            # class not injected (e.g. a model family we never touch) -- skip its rule
            continue
        insert += f"{indent}elif m is {cls}:\n{indent}    {rule}\n"
    if not insert:
        return "no target classes present in tasks namespace"

    patched = body.replace(m.group(0), insert + m.group(0), 1)
    code = compile(patched, str(path), "exec")
    exec(code, T.__dict__)  # noqa: S102 - redefining parse_model inside its own module
    T.parse_model = T.__dict__["parse_model"]
    names = [c for c in BRANCHES if c in T.__dict__]
    return f"parse_model patched with {names}"


def prepare() -> None:
    import extract_fork_modules as E
    injected = E.build_patcher()
    print(f"modules injected: {injected}")
    print(patch_parse_model())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--train", default="", help="model key to fine-tune after patching")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--name", default="")
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_night75b" / "data.yaml"))
    ap.add_argument("--one-epoch", action="store_true", help="smoke test only")
    ap.add_argument("--init", default="", help="start from this checkpoint instead of the EDS weight "
                                              "(used to extend an interrupted short run)")
    args = ap.parse_args()

    prepare()
    if args.check or not args.train:
        # prove the patch works by building an 8-class model from the HR yaml
        from ultralytics import YOLO
        import ultralytics.nn.tasks as T
        for key, w in (("HR", "hr_eds1.pt"), ("LIM", "lim_eds1.pt"),
                       ("DOAM", "doam_eds1.pt"), ("NextYOLO", "nextvit_yolov8_eds1.pt")):
            try:
                m = YOLO(str(ROOT / "weights" / w))
                cfg = m.model.yaml
                nc = 8
                with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
                    built, _ = T.parse_model(cfg, ch=3, nc=nc, verbose=False) \
                        if "verbose" in T.parse_model.__code__.co_varnames \
                        else T.parse_model(cfg, ch=3, nc=nc)
                print(f"  {key:<10} parse_model OK  nc={nc}  layers={len(built)}")
            except Exception as exc:  # noqa: BLE001
                print(f"  {key:<10} FAIL {type(exc).__name__}: {str(exc)[:90]}")
        return 0

    import extract_fork_modules as E2  # noqa: F401  (already imported in prepare)
    from ultralytics import YOLO

    MODELS = {
        "HR": "hr_eds1.pt", "LIM": "lim_eds1.pt", "DOAM": "doam_eds1.pt",
        "NextYOLO": "nextvit_yolov8_eds1.pt", "NextRTDETR": "nextvit_rtdetr.pt",
    }
    if args.train not in MODELS:
        print(f"unknown model {args.train}")
        return 1
    name = args.name or f"HT_{args.train}"
    init_path = Path(args.init) if args.init else (ROOT / "weights" / MODELS[args.train])
    if not init_path.is_absolute():
        init_path = ROOT / init_path
    print(f"init: {init_path}", flush=True)
    model = YOLO(str(init_path))
    model.train(data=args.data, epochs=1 if args.one_epoch else args.epochs,
                imgsz=args.imgsz, batch=args.batch, lr0=0.0008, cls=0.625, box=7.5,
                scale=0.3, mosaic=0.5, mixup=0.05, flipud=0.5, close_mosaic=6,
                warmup_epochs=2, workers=args.workers, seed=0,
                project=str(ROOT / "runs" / "first_test"), name=name,
                exist_ok=False, pretrained=False, verbose=True, plots=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
