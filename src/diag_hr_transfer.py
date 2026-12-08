"""Diagnose why the fork architectures cold-started: did the EDS weights transfer at all?

    python src/diag_hr_transfer.py

Background.  HT_HR40 (highest-resolution neck variant, 40 epochs, EDS-1 initialised) reached
only 0.5487, and R1/R4 both noted its first epoch was 0.0202 while H1 (same recipe, different
backbone) started at 0.3683.  A cold start means the pretrained weights did not transfer, so
the 0.5487 says nothing about the architecture.

Two candidate causes, both checkable without training:
  1. ultralytics rebuilds the model from yaml with nc=8 and then copies the checkpoint's
     tensors by KEY.  If the fork's yaml produces different module names/order than the
     checkpoint, every key misses and nothing transfers.
  2. The rebuild succeeds but the detection head is legitimately re-initialised (expected);
     in that case the backbone split should still match.

This script reports, for each fork checkpoint, how many state-dict keys of the rebuilt
nc=8 model are found in the checkpoint, and how many matched with the same shape.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

WEIGHTS = {
    "HR": "hr_eds1.pt",
    "LIM": "lim_eds1.pt",
    "DOAM": "doam_eds1.pt",
    "NextYOLO": "nextvit_yolov8_eds1.pt",
    "HGNetV2(H1 ref)": "hgnetv2_eds1.pt",
}


def main() -> int:
    import torch

    import extract_fork_modules as E
    E.build_patcher()
    try:
        import patch_parse_model as P
        print(P.patch_parse_model())
    except Exception as exc:  # noqa: BLE001
        print(f"parse_model patch skipped: {type(exc).__name__}: {exc}")

    import ultralytics.nn.tasks as T

    print(f"\n{'model':<16}{'ckpt keys':>10}{'built keys':>11}{'matched':>9}"
          f"{'shape-ok':>10}{'transfer%':>10}")
    for name, wn in WEIGHTS.items():
        p = ROOT / "weights" / wn
        if not p.is_file():
            print(f"{name:<16} (missing)")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck_model = ck.get("model") if isinstance(ck, dict) else ck
        ck_sd = ck_model.state_dict()
        yaml = getattr(ck_model, "yaml", None)
        if not isinstance(yaml, dict):
            print(f"{name:<16} (no yaml in checkpoint)")
            continue
        # rebuild exactly like a training run does: same yaml, nc = 8
        try:
            # ultralytics 8.4 signature is parse_model(d, ch, verbose); nc comes from d
            built, _ = T.parse_model(yaml, ch=3, verbose=False)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:<16} rebuild FAILED: {type(exc).__name__}: {str(exc)[:60]}")
            continue
        built_sd = built.state_dict()
        # DetectionModel wraps the layer list in self.model, so checkpoint keys look like
        # "model.0.conv.weight" while parse_model returns the bare Sequential with
        # "0.conv.weight".  Normalise before comparing or everything reports 0%.
        ck_norm = {k.removeprefix("model."): v for k, v in ck_sd.items()}
        matched = sum(1 for k in built_sd if k in ck_norm)
        shape_ok = sum(1 for k in built_sd
                       if k in ck_norm and ck_norm[k].shape == built_sd[k].shape)
        pct = shape_ok / max(1, len(built_sd)) * 100
        print(f"{name:<16}{len(ck_sd):>10}{len(built_sd):>11}{matched:>9}"
              f"{shape_ok:>10}{pct:>9.1f}%")
        if pct < 90:
            miss = [k for k in built_sd if k not in ck_norm][:3]
            print(f"    first missing keys: {miss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
