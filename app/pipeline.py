"""Process one invoice PDF end to end: dedupe upload, extract, check, route, store.

process_invoice(pdf_path) is idempotent per file: uploading the same bytes
again returns the invoice already stored for them.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Optional

from app.db import transaction
from app.extraction import ExtractionResult, extract_invoice
from app.models import Finding, Invoice, InvoiceLine, InvoiceStatus
from app.rules import check_invoice, load_context, normalize_invoice_number, route


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def process_invoice(pdf_path: str | Path) -> dict:
    """Returns {"invoice_id", "status", "duplicate_upload", "findings": [...]}."""
    sha = file_sha256(pdf_path)
    existing = _find_by_sha(sha)
    if existing:
        return existing

    extraction = extract_invoice(pdf_path)  # slow API call: kept outside the transaction
    invoice = _build_invoice(extraction, pdf_path, sha)

    try:
        with transaction() as conn:
            _insert_invoice(conn, invoice)

            context = load_context(conn, invoice)
            invoice.vendor_id = context.vendor.id if context.vendor else None
            findings = check_invoice(invoice, context, extraction.arithmetic_problems,
                                     extraction.extraction_failed)
            for f in findings:
                f.id = uuid.uuid4().hex
            status = route(findings)
            invoice.status = status

            conn.execute("UPDATE invoices SET vendor_id = ?, status = ?, updated_at = ? WHERE id = ?",
                         (invoice.vendor_id, status.value, invoice.updated_at.isoformat(), invoice.id))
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
    except sqlite3.IntegrityError:
        # Same file stored by a concurrent upload while we were extracting.
        existing = _find_by_sha(sha)
        if existing:
            return existing
        raise

    return {
        "invoice_id": invoice.id,
        "status": status.value,
        "duplicate_upload": False,
        "findings": [{"rule": f.rule.value, "severity": f.severity.value, "message": f.message}
                     for f in findings],
    }


def _find_by_sha(sha: str) -> Optional[dict]:
    with transaction() as conn:
        row = conn.execute("SELECT id, status FROM invoices WHERE file_sha256 = ?", (sha,)).fetchone()
    if row is None:
        return None
    return {"invoice_id": row["id"], "status": row["status"], "duplicate_upload": True, "findings": []}


def _build_invoice(extraction: ExtractionResult, pdf_path: str | Path, sha: str) -> Invoice:
    """An Invoice from what was extracted; just the file details if extraction failed."""
    base = {"id": uuid.uuid4().hex, "source_file": str(pdf_path), "file_sha256": sha}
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


def _insert_invoice(conn: sqlite3.Connection, invoice: Invoice) -> None:
    _insert_row(conn, "invoices", invoice.model_dump(mode="json", exclude={"lines"}))
    for line in invoice.lines:
        _insert_row(conn, "invoice_lines", {"invoice_id": invoice.id, **line.model_dump(mode="json")})


def _insert_row(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = list(row)
    conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                 [row[c] for c in cols])
