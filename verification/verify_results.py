"""Independent verification helpers for EnergyTwin final result CSVs.

Usage:
  python verification/verify_results.py --results results_v2 --log verification/verification_pass.log
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable


REQUIRED_COLUMNS = {"timestamp", "split", "y_true", "y_pred", "p_risk", "lo", "hi", "is_peak", "is_onset"}
VALID_SPLITS = {"train", "val", "cal", "test", "holdout"}
SUMMARY_FILES = ("split_summary.csv", "exp0_baseline_summary.csv", "exp1_fair_benchmark.csv")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def mae(rows: Iterable[dict[str, str]]) -> tuple[float, int]:
    values = [abs(float(row["y_true"]) - float(row["y_pred"])) for row in rows]
    return (sum(values) / len(values), len(values)) if values else (0.0, 0)


def weighted_mae_check(rows: list[dict[str, str]]) -> tuple[bool, str]:
    if not {"y_true", "y_pred", "is_peak"} <= set(rows[0]):
        return False, "missing weighted-MAE columns"

    non_peak = [r for r in rows if int(float(r["is_peak"])) == 0]
    peak = [r for r in rows if int(float(r["is_peak"])) == 1]
    mae_all, n_all = mae(rows)
    mae_np, n_np = mae(non_peak)
    mae_p, n_p = mae(peak)

    if n_np == 0 or n_p == 0:
        return False, f"missing non-peak ({n_np}) or peak ({n_p}) rows"

    max_np = max(float(r["y_true"]) for r in non_peak)
    min_p = min(float(r["y_true"]) for r in peak)
    mono_ok = max_np < min_p

    reconstructed = (n_np * mae_np + n_p * mae_p) / n_all
    identity_ok = math.isclose(mae_all, reconstructed, rel_tol=1e-9, abs_tol=1e-9)
    global_bound_ok = min(mae_np, mae_p) <= mae_all <= max(mae_np, mae_p)
    all_ok = mono_ok and identity_ok and global_bound_ok
    return all_ok, (
        f"MAE_all={mae_all:.12g}; MAE_nonpeak={mae_np:.12g}; MAE_peak={mae_p:.12g}; "
        f"N={n_all}; N_nonpeak={n_np}; N_peak={n_p}; "
        f"monotonic={'PASS' if mono_ok else 'FAIL'} ({max_np:.4g}<{min_p:.4g}); "
        f"identity={'PASS' if identity_ok else 'FAIL'}; "
        f"global_bound={'PASS' if global_bound_ok else 'FAIL'}"
    )


def verify_pred_file(path: Path) -> list[str]:
    messages: list[str] = []
    rows = read_csv(path)
    if not rows:
        return [f"FAIL {path.name}: empty CSV"]

    missing = REQUIRED_COLUMNS - set(rows[0])
    if missing:
        return [f"FAIL {path.name}: missing standardized columns: {sorted(missing)}"]

    splits = {str(r["split"]).strip().lower() for r in rows}
    unknown = splits - VALID_SPLITS
    if unknown:
        messages.append(f"FAIL {path.name}: unknown split values: {sorted(unknown)}")
    else:
        messages.append(f"PASS {path.name}: standardized schema & split values")

    for split in sorted(splits & VALID_SPLITS):
        split_rows = [r for r in rows if str(r["split"]).strip().lower() == split]
        peak_count = sum(int(float(r["is_peak"])) == 1 for r in split_rows)
        onset_count = sum(int(float(r["is_onset"])) == 1 for r in split_rows)
        messages.append(
            f"{path.name} {split}: rows={len(split_rows)} peaks={peak_count} onsets={onset_count}"
        )
        ok, detail = weighted_mae_check(split_rows)
        messages.append(("PASS " if ok else "FAIL ") + f"{path.name} [{split}]: " + detail)

    return messages


def verify_summary_tables(results_dir: Path) -> list[str]:
    messages: list[str] = []
    for fname in SUMMARY_FILES:
        fpath = results_dir / fname
        if not fpath.exists():
            messages.append(f"FAIL {fname}: file missing")
            continue
        rows = read_csv(fpath)
        if not rows:
            messages.append(f"FAIL {fname}: empty CSV")
            continue
        mae_cols = [c for c in rows[0] if "MAE" in c]
        nan_count = 0
        for r in rows:
            for c in mae_cols:
                val = str(r.get(c, "")).strip().lower()
                if val in ("", "nan", "none", "inf", "-inf"):
                    nan_count += 1
        if nan_count:
            messages.append(f"FAIL {fname}: {nan_count} NaN/empty MAE entries across {mae_cols}")
        else:
            messages.append(f"PASS {fname}: {len(rows)} rows, zero NaN MAE values")
    return messages


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results_v2"))
    parser.add_argument("--log", type=Path, default=Path("verification/verification_pass.log"))
    args = parser.parse_args()

    pred_files = sorted(args.results.glob("*_preds.csv"))
    if not pred_files:
        message = f"PENDING: no *_preds.csv files found in {args.results}"
        args.log.write_text(message + "\n", encoding="utf-8")
        print(message)
        return 2

    lines: list[str] = []
    failed = False
    for path in pred_files:
        for line in verify_pred_file(path):
            lines.append(line)
            if line.startswith("FAIL"):
                failed = True

    for line in verify_summary_tables(args.results):
        lines.append(line)
        if line.startswith("FAIL"):
            failed = True

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
