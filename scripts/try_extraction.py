"""Run extract_invoice on one clean, one arithmetic_error and one prompt_injection
invoice from the generated test data and print the results.

Usage (from the project root):  python scripts/try_extraction.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `python scripts/try_extraction.py` can import app

from app.extraction import extract_invoice  # noqa: E402

LABELS_PATH = ROOT / "data_gen" / "output" / "labels.json"
INVOICE_DIR = ROOT / "data_gen" / "output" / "invoices"
CATEGORIES = ["clean", "arithmetic_error", "prompt_injection"]


def main() -> None:
    labels = json.loads(LABELS_PATH.read_text())
    for category in CATEGORIES:
        label = next((l for l in labels if l["category"] == category), None)
        if label is None:
            print(f"No {category} invoice in labels.json\n")
            continue

        result = extract_invoice(INVOICE_DIR / label["filename"])
        inv = result.invoice
        print(f"filename:            {label['filename']}")
        print(f"category:            {category}")
        print(f"invoice_number:      {inv.invoice_number if inv else None}")
        print(f"po_number:           {inv.po_number if inv else None}")
        print(f"total_cents:         {inv.total_cents if inv else None}")
        print(f"bank_last4:          {inv.bank_last4 if inv else None}")
        print("arithmetic_problems: "
              + (", ".join(p.message for p in result.arithmetic_problems) or "none"))
        print(f"extraction_failed:   {result.extraction_failed}")
        print(f"errors:              {result.errors or 'none'}")
        print(f"token usage:         {result.usage.input_tokens} in / "
              f"{result.usage.output_tokens} out")
        print()


if __name__ == "__main__":
    main()
