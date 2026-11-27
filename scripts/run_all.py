"""Reset the database, run every generated invoice through the pipeline, and
score the results against data_gen/output/labels.json.

Usage (from the project root):  python scripts/run_all.py
This calls Claude once or twice per invoice (60 invoices).
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_gen"))

from app.db import DB_PATH  # noqa: E402
from app.pipeline import process_invoice  # noqa: E402
from generate import seed_database  # noqa: E402

LABELS_PATH = ROOT / "data_gen" / "output" / "labels.json"
INVOICE_DIR = ROOT / "data_gen" / "output" / "invoices"


def reset_database() -> None:
    """Delete ap.db and re-seed vendors, POs and receipts (PDFs are left alone)."""
    DB_PATH.unlink(missing_ok=True)
    seed_database()


def main() -> None:
    labels = json.loads(LABELS_PATH.read_text())
    reset_database()

    status_correct = 0
    tp, fp, fn = Counter(), Counter(), Counter()
    mismatches = []
    started = time.time()

    for n, label in enumerate(labels, start=1):
        result = process_invoice(INVOICE_DIR / label["filename"])

        # Status: a null expected_status means the upload should be recognised
        # as a re-upload of an existing file.
        if label["expected_status"] is None:
            status_ok = result["duplicate_upload"]
            got_status = "duplicate_upload" if result["duplicate_upload"] else result["status"]
        else:
            status_ok = not result["duplicate_upload"] and result["status"] == label["expected_status"]
            got_status = result["status"]
        status_correct += status_ok

        expected = set(label["expected_findings"])
        actual = {f["rule"] for f in result["findings"] if f["severity"] != "info"}
        for rule in expected & actual:
            tp[rule] += 1
        for rule in actual - expected:
            fp[rule] += 1
        for rule in expected - actual:
            fn[rule] += 1

        ok = status_ok and expected == actual
        print(f"[{n:2d}/{len(labels)}] {'ok  ' if ok else 'MISS'} {label['filename']} "
              f"{label['category']:<20} {got_status}")
        if not ok:
            mismatches.append((label, got_status, actual, result["findings"]))

    print(f"\n=== Mismatches ({len(mismatches)}) ===")
    for label, got_status, actual, findings in mismatches:
        print(f"{label['filename']} ({label['category']})")
        print(f"  status:   expected {label['expected_status'] or 'duplicate_upload'}, got {got_status}")
        print(f"  findings: expected {sorted(set(label['expected_findings']))}, got {sorted(actual)}")
        for f in findings:
            print(f"    - [{f['severity']}] {f['rule']}: {f['message']}")

    print("\n=== Summary ===")
    print(f"Status accuracy: {status_correct}/{len(labels)} ({100 * status_correct / len(labels):.1f}%)")
    print(f"Elapsed: {time.time() - started:.0f}s")
    print(f"\n{'finding type':<24}{'TP':>4}{'FP':>4}{'FN':>4}{'precision':>11}{'recall':>8}")
    for rule in sorted(set(tp) | set(fp) | set(fn)):
        t, p, n_ = tp[rule], fp[rule], fn[rule]
        precision = f"{t / (t + p):.2f}" if t + p else "-"
        recall = f"{t / (t + n_):.2f}" if t + n_ else "-"
        print(f"{rule:<24}{t:>4}{p:>4}{n_:>4}{precision:>11}{recall:>8}")


if __name__ == "__main__":
    main()
