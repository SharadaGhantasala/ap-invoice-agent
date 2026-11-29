"""Process invoice PDFs end to end: dedupe upload, extract, check, route, store.

Two steps, so an API can hand back an id before the slow part runs:
  1. register_invoice(pdf_path): dedupes by file SHA-256 and stores a
     placeholder row (status "received"). Idempotent per file.
  2. process_registered_invoice(invoice_id): extracts with Claude, then in
     one transaction fills in the invoice, runs the rules, saves findings,
     sets the routed status and records a decision.
process_invoice(pdf_path) runs both.

"Prior invoices" for the rules are those registered earlier (lower rowid).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.db import transaction
from app.extraction import ExtractionResult, extract_invoice
from app.models import Invoice, InvoiceLine, InvoiceStatus
from app.rules import check_invoice, load_context, normalize_invoice_number, route

log = logging.getLogger(__name__)

# Extraction cache: one JSON ExtractionResult per file hash, so re-running the
# pipeline on the same PDFs (e.g. scripts/run_all.py) skips the Claude calls.
# Results only hold the bank account hash and last 4 digits, never the raw
# number. Failed extractions aren't cached, so a transient error is retried.
# Set NO_EXTRACTION_CACHE=1 to bypass it (no reads or writes).
EXTRACTION_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "extractions"

# Invoices are processed one at a time, in upload order. Duplicate detection
# and billed-quantity checks compare against earlier invoices, so those must be
# fully processed (fields, lines and findings stored) before a later one is
# checked. Without this, two uploads processed in parallel would each miss the
# other, and a resend could slip through as a clean invoice. A lock alone gives
# one-at-a-time but not order, so the holder first processes any earlier
# uploads still waiting.
_processing_lock = threading.Lock()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def process_invoice(pdf_path: str | Path) -> dict:
    """Returns {"invoice_id", "status", "duplicate_upload", "findings": [...]}."""
    registered = register_invoice(pdf_path)
    if registered["duplicate_upload"]:
        return registered
    return process_registered_invoice(registered["invoice_id"])


def register_invoice(pdf_path: str | Path) -> dict:
    """Store a placeholder invoice for this file, or return the existing one."""
    sha = file_sha256(pdf_path)
    existing = find_by_sha(sha)
    if existing:
        return existing
    placeholder = Invoice(id=uuid.uuid4().hex, invoice_number="", source_file=str(pdf_path),
                          file_sha256=sha)
    try:
        with transaction() as conn:
            _insert_row(conn, "invoices", placeholder.model_dump(mode="json", exclude={"lines"}))
    except sqlite3.IntegrityError:
        # The same file was registered by a concurrent upload.
        existing = find_by_sha(sha)
        if existing:
            return existing
        raise
    return {"invoice_id": placeholder.id, "status": placeholder.status.value,
            "duplicate_upload": False, "findings": []}


def process_registered_invoice(invoice_id: str) -> dict:
    """Extract, check, route and store a registered invoice, after any earlier
    uploads that are still waiting (see _processing_lock)."""
    with _processing_lock:
        for earlier_id in _waiting_before(invoice_id):
            try:
                _process_one(earlier_id)
            except Exception:
                log.exception("Processing invoice %s failed", earlier_id)
        if _status_of(invoice_id) not in (None, InvoiceStatus.RECEIVED.value):
            return _stored_result(invoice_id)  # an earlier caller already did it
        return _process_one(invoice_id)


def _waiting_before(invoice_id: str) -> list[str]:
    """Ids of invoices uploaded before this one that are still unprocessed."""
    with transaction() as conn:
        rows = conn.execute(
            "SELECT id FROM invoices WHERE status = ? AND rowid < "
            "(SELECT rowid FROM invoices WHERE id = ?) ORDER BY rowid",
            (InvoiceStatus.RECEIVED.value, invoice_id)).fetchall()
    return [r["id"] for r in rows]


def _status_of(invoice_id: str) -> Optional[str]:
    with transaction() as conn:
        row = conn.execute("SELECT status FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
    return row["status"] if row else None


def _stored_result(invoice_id: str) -> dict:
    with transaction() as conn:
        status = conn.execute("SELECT status FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        findings = conn.execute("SELECT rule, severity, message FROM findings WHERE invoice_id = ? "
                                "ORDER BY rowid", (invoice_id,)).fetchall()
    return {"invoice_id": invoice_id, "status": status["status"], "duplicate_upload": False,
            "findings": [dict(f) for f in findings]}


def _process_one(invoice_id: str) -> dict:
    with transaction() as conn:
        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
    if row is None:
        raise KeyError(f"no invoice {invoice_id}")
    if row["status"] != InvoiceStatus.RECEIVED.value:
        raise ValueError(f"invoice {invoice_id} was already processed (status {row['status']})")

    # Slow API call (unless cached): kept outside the transaction.
    extraction = _extract_with_cache(row["source_file"], row["file_sha256"])
    invoice = _build_invoice(extraction, row)

    with transaction() as conn:
        _update_invoice(conn, invoice)

        context = load_context(conn, invoice)
        invoice.vendor_id = context.vendor.id if context.vendor else None
        findings = check_invoice(invoice, context, extraction.arithmetic_problems,
                                 extraction.extraction_failed)
        for f in findings:
            f.id = uuid.uuid4().hex
        status = route(findings)

        conn.execute("UPDATE invoices SET vendor_id = ?, status = ? WHERE id = ?",
                     (invoice.vendor_id, status.value, invoice.id))
        for f in findings:
            _insert_row(conn, "findings", f.model_dump(mode="json"))
        _insert_row(conn, "decisions", {
            "invoice_id": invoice.id,
            "from_status": InvoiceStatus.RECEIVED.value,
            "to_status": status.value,
            "decided_by": "rules",
            "rationale": "; ".join(f"{f.rule.value}: {f.message}" for f in findings) or "no findings",
            "finding_ids_json": json.dumps([f.id for f in findings]),
        })

    return {
        "invoice_id": invoice.id,
        "status": status.value,
        "duplicate_upload": False,
        "findings": [{"rule": f.rule.value, "severity": f.severity.value, "message": f.message}
                     for f in findings],
    }


def _extract_with_cache(pdf_path: str, sha: Optional[str]) -> ExtractionResult:
    if os.environ.get("NO_EXTRACTION_CACHE") == "1" or not sha:
        return extract_invoice(pdf_path)
    cache_file = EXTRACTION_CACHE_DIR / f"{sha}.json"
    if cache_file.exists():
        try:
            return ExtractionResult.model_validate_json(cache_file.read_text())
        except ValueError:  # corrupt or from an older format: extract again
            log.warning("Ignoring unreadable extraction cache file %s", cache_file)
    result = extract_invoice(pdf_path)
    if not result.extraction_failed:
        EXTRACTION_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json(indent=2))
        tmp.replace(cache_file)  # atomic: never leaves a half-written cache file
    return result


def find_by_sha(sha: str) -> Optional[dict]:
    with transaction() as conn:
        row = conn.execute("SELECT id, status FROM invoices WHERE file_sha256 = ?", (sha,)).fetchone()
    if row is None:
        return None
    return {"invoice_id": row["id"], "status": row["status"], "duplicate_upload": True, "findings": []}


def _build_invoice(extraction: ExtractionResult, row: sqlite3.Row) -> Invoice:
    """The registered invoice filled in with what was extracted (if anything)."""
    base = {"id": row["id"], "source_file": row["source_file"], "file_sha256": row["file_sha256"],
            "created_at": row["created_at"], "updated_at": datetime.now(timezone.utc)}
    ex = extraction.invoice
    if ex is None:
        return Invoice(**base, invoice_number="")
    return Invoice(
        **base,
        invoice_number=ex.invoice_number,
        invoice_number_norm=normalize_invoice_number(ex.invoice_number),
        vendor_name=ex.vendor_name,
        po_number=ex.po_number,
        invoice_date=ex.invoice_date,
        due_date=ex.due_date,
        bank_account_hash=ex.bank_account_hash,
        bank_last4=ex.bank_last4,
        remit_email=ex.remit_email,
        subtotal_cents=ex.subtotal_cents,
        tax_cents=ex.tax_cents,
        shipping_cents=ex.shipping_cents,
        total_cents=ex.total_cents,
        lines=[InvoiceLine(line_number=i, sku=l.sku, description=l.description, quantity=l.quantity,
                           unit_price_cents=l.unit_price_cents, amount_cents=l.amount_cents)
               for i, l in enumerate(ex.lines, start=1)],
    )


def _update_invoice(conn: sqlite3.Connection, invoice: Invoice) -> None:
    """Fill in the placeholder row's extracted fields and insert its lines."""
    data = invoice.model_dump(mode="json", exclude={"id", "lines", "created_at", "status"})
    conn.execute(f"UPDATE invoices SET {', '.join(f'{c} = ?' for c in data)} WHERE id = ?",
                 [*data.values(), invoice.id])
    for line in invoice.lines:
        _insert_row(conn, "invoice_lines", {"invoice_id": invoice.id, **line.model_dump(mode="json")})


def _insert_row(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = list(row)
    conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                 [row[c] for c in cols])
