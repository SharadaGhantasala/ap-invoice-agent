"""Deterministic rules engine for invoices.

- load_context(conn, invoice): gathers vendor, PO, receipts and prior invoices
  from the database. The only function here that touches the DB.
- check_invoice(invoice, context, arithmetic_problems, extraction_failed):
  pure; returns the list of Findings.
- route(findings): picks the InvoiceStatus from the findings' severities.

Billing rule: prior invoices with a DUPLICATE finding are left out of billed
quantities and amounts, and billed amounts are valued at PO unit prices. Possible duplicates still count, since nobody has
confirmed them yet.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from typing import Optional, Protocol, Sequence

from rapidfuzz.distance import Levenshtein

from app.config import (
    APPROVAL_THRESHOLDS_CENTS,
    DUPLICATE_AMOUNT_TOLERANCE_PCT,
    DUPLICATE_DATE_WINDOW_DAYS,
    DUPLICATE_MAX_EDIT_DISTANCE,
    PRICE_TOLERANCE_PCT,
    THRESHOLD_SPLITTING_PCT,
)
from app.models import (
    Finding,
    FindingSeverity,
    FindingType,
    Invoice,
    InvoiceLine,
    InvoiceStatus,
    POLine,
    POStatus,
    PurchaseOrder,
    Vendor,
)

CRITICAL, WARNING, INFO = FindingSeverity.CRITICAL, FindingSeverity.WARNING, FindingSeverity.INFO


class ArithmeticProblemLike(Protocol):
    """Shape of app.extraction.ArithmeticProblem (kept as a protocol so the
    rules don't import the Claude client)."""

    message: str
    line_index: Optional[int]
    expected_cents: Optional[int]
    actual_cents: Optional[int]


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------


@dataclass
class PriorInvoice:
    """An invoice stored before the one being checked."""

    id: str
    vendor_id: Optional[str]
    po_number: Optional[str]
    number_norm: str
    invoice_date: Optional[date]
    total_cents: int
    lines: list[InvoiceLine]
    is_duplicate: bool  # has a DUPLICATE finding


@dataclass
class RuleContext:
    vendor: Optional[Vendor] = None
    po: Optional[PurchaseOrder] = None
    received_qty: dict[int, int] = field(default_factory=dict)  # po line_number -> qty received
    prior_invoices: list[PriorInvoice] = field(default_factory=list)


def load_context(conn: sqlite3.Connection, invoice: Invoice) -> RuleContext:
    """Build the RuleContext for an invoice from the database."""
    ctx = RuleContext()

    # Vendor: the stored vendor_id if set, else match the printed name.
    if invoice.vendor_id:
        row = conn.execute("SELECT * FROM vendors WHERE id = ?", (invoice.vendor_id,)).fetchone()
        ctx.vendor = Vendor(**dict(row)) if row else None
    elif invoice.vendor_name:
        vendors = [Vendor(**dict(r)) for r in conn.execute("SELECT * FROM vendors")]
        ctx.vendor = match_vendor(invoice.vendor_name, vendors)

    # PO, its lines, and quantities received across all receipts.
    if invoice.po_number:
        row = conn.execute("SELECT * FROM purchase_orders WHERE po_number = ?",
                           (invoice.po_number.strip(),)).fetchone()
        if row:
            lines = conn.execute("SELECT * FROM po_lines WHERE po_id = ? ORDER BY line_number",
                                 (row["id"],)).fetchall()
            ctx.po = PurchaseOrder(**dict(row), lines=[POLine(**dict(l)) for l in lines])
            ctx.received_qty = {
                r["po_line_number"]: r["qty"] for r in conn.execute(
                    "SELECT rl.po_line_number, SUM(rl.quantity_received) AS qty "
                    "FROM receipt_lines rl JOIN receipts r ON r.id = rl.receipt_id "
                    "WHERE r.po_id = ? GROUP BY rl.po_line_number", (row["id"],))
            }

    # Invoices stored before this one (lower rowid) for the same vendor or PO.
    vendor_id = ctx.vendor.id if ctx.vendor else None
    rows = conn.execute(
        """
        SELECT i.*, EXISTS (SELECT 1 FROM findings f
                            WHERE f.invoice_id = i.id AND f.rule = ?) AS is_duplicate
        FROM invoices i
        WHERE i.id != ?
          AND i.rowid < COALESCE((SELECT rowid FROM invoices WHERE id = ?), 9223372036854775807)
          AND (i.vendor_id = ? OR i.po_number = ?)
        ORDER BY i.rowid
        """,
        (FindingType.DUPLICATE.value, invoice.id, invoice.id, vendor_id, invoice.po_number),
    ).fetchall()
    for r in rows:
        lines = conn.execute("SELECT * FROM invoice_lines WHERE invoice_id = ? ORDER BY line_number",
                             (r["id"],)).fetchall()
        ctx.prior_invoices.append(PriorInvoice(
            id=r["id"],
            vendor_id=r["vendor_id"],
            po_number=r["po_number"],
            number_norm=r["invoice_number_norm"] or normalize_invoice_number(r["invoice_number"]),
            invoice_date=date.fromisoformat(r["invoice_date"][:10]) if r["invoice_date"] else None,
            total_cents=r["total_cents"],
            lines=[InvoiceLine(**dict(l)) for l in lines],
            is_duplicate=bool(r["is_duplicate"]),
        ))
    return ctx


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def normalize_invoice_number(s: str) -> str:
    """'INV-0042' -> '42', 'ACM-00042' -> '42', '0000' -> '0'."""
    s = re.sub(r"[^A-Z0-9]", "", (s or "").upper())
    s = re.sub(r"^[A-Z]+", "", s)
    return s.lstrip("0") or "0"


def _norm_text(s: Optional[str]) -> str:
    return " ".join((s or "").split()).casefold()


def match_vendor(name: str, vendors: Sequence[Vendor]) -> Optional[Vendor]:
    """Case-insensitive, whitespace-normalized exact name match."""
    target = _norm_text(name)
    return next((v for v in vendors if _norm_text(v.name) == target), None) if target else None


def match_po_line(line: InvoiceLine, po: PurchaseOrder) -> Optional[POLine]:
    """Match by SKU, falling back to description."""
    if line.sku:
        for po_line in po.lines:
            if po_line.sku and _norm_text(po_line.sku) == _norm_text(line.sku):
                return po_line
    for po_line in po.lines:
        if _norm_text(po_line.description) == _norm_text(line.description):
            return po_line
    return None


def _email_domain(email: Optional[str]) -> Optional[str]:
    return email.rsplit("@", 1)[1].strip().lower() if email and "@" in email else None


def check_invoice(
    invoice: Invoice,
    context: RuleContext,
    arithmetic_problems: Sequence[ArithmeticProblemLike] = (),
    extraction_failed: bool = False,
) -> list[Finding]:
    """Run every rule against one invoice. Pure: no DB, no API."""
    findings: list[Finding] = []

    def add(rule: FindingType, severity: FindingSeverity, message: str, **extra) -> None:
        findings.append(Finding(invoice_id=invoice.id, rule=rule, severity=severity,
                                message=message, **extra))

    if extraction_failed:
        add(FindingType.EXTRACTION_FAILED, WARNING, "Invoice data could not be extracted")
        return findings

    for p in arithmetic_problems:
        line_no = None
        if p.line_index is not None and 1 <= p.line_index <= len(invoice.lines):
            line_no = invoice.lines[p.line_index - 1].line_number
        add(FindingType.ARITHMETIC_MISMATCH, WARNING, p.message, invoice_line_number=line_no,
            expected_cents=p.expected_cents, actual_cents=p.actual_cents)

    vendor = context.vendor
    if vendor is None:
        add(FindingType.UNKNOWN_VENDOR, WARNING,
            f"Vendor {invoice.vendor_name!r} does not match any vendor on file")

    if vendor is not None:
        _check_duplicates(invoice, vendor, context, add)
    # A confirmed duplicate is left out of billed totals, so its own
    # quantities and amounts aren't checked against the PO either.
    is_duplicate = FindingType.DUPLICATE in (f.rule for f in findings)
    _check_po(invoice, context, add, check_billing=not is_duplicate)
    if vendor is not None:
        if (vendor.bank_account_hash and invoice.bank_account_hash
                and invoice.bank_account_hash != vendor.bank_account_hash):
            add(FindingType.BANK_CHANGE, CRITICAL,
                f"Bank account ending {invoice.bank_last4} differs from the account on file "
                f"ending {vendor.bank_last4}")
        remit_domain = _email_domain(invoice.remit_email)
        if remit_domain and vendor.email_domain and remit_domain != vendor.email_domain.lower():
            add(FindingType.REMIT_DOMAIN_MISMATCH, WARNING,
                f"Remit-to domain {remit_domain} differs from vendor domain {vendor.email_domain}")

    for limit in APPROVAL_THRESHOLDS_CENTS:
        if limit * (100 - THRESHOLD_SPLITTING_PCT) <= invoice.total_cents * 100 and invoice.total_cents < limit:
            add(FindingType.THRESHOLD_SPLITTING, INFO,
                f"Total {invoice.total_cents} is within {THRESHOLD_SPLITTING_PCT}% below the "
                f"approval threshold {limit}", expected_cents=limit, actual_cents=invoice.total_cents)
    return findings


def _check_po(invoice: Invoice, context: RuleContext, add, check_billing: bool = True) -> None:
    po = context.po
    if po is None:
        msg = (f"PO {invoice.po_number} not found" if invoice.po_number
               else "Invoice has no PO number")
        add(FindingType.NO_PO, WARNING, msg)
        return
    if po.status in (POStatus.CLOSED, POStatus.CANCELLED):
        add(FindingType.PO_CLOSED, WARNING, f"PO {po.po_number} is {po.status.value}")

    # Match lines; flag unmatched lines and price variances.
    this_qty: dict[int, int] = {}
    first_invoice_line: dict[int, int] = {}
    for line in invoice.lines:
        po_line = match_po_line(line, po)
        if po_line is None:
            add(FindingType.UNMATCHED_LINE, WARNING,
                f"Line {line.line_number} ({line.sku or line.description}) matches no line on "
                f"PO {po.po_number}", invoice_line_number=line.line_number)
            continue
        this_qty[po_line.line_number] = this_qty.get(po_line.line_number, 0) + line.quantity
        first_invoice_line.setdefault(po_line.line_number, line.line_number)
        expected = po_line.unit_price_cents
        if abs(line.unit_price_cents - expected) * 100 > PRICE_TOLERANCE_PCT * expected:
            add(FindingType.PRICE_VARIANCE, WARNING,
                f"Line {line.line_number}: unit price {line.unit_price_cents} differs from PO "
                f"price {expected} by more than {PRICE_TOLERANCE_PCT}%",
                invoice_line_number=line.line_number, expected_cents=expected,
                actual_cents=line.unit_price_cents)
    if not check_billing:
        return

    # What earlier invoices billed on this PO (confirmed duplicates excluded).
    counted = [p for p in context.prior_invoices
               if p.po_number == po.po_number and not p.is_duplicate]
    prior_qty: dict[int, int] = {}
    for prior in counted:
        for line in prior.lines:
            po_line = match_po_line(line, po)
            if po_line:
                prior_qty[po_line.line_number] = prior_qty.get(po_line.line_number, 0) + line.quantity

    for po_line_number, qty in this_qty.items():
        billed = prior_qty.get(po_line_number, 0) + qty
        received = context.received_qty.get(po_line_number, 0)
        if billed > received:
            add(FindingType.QTY_EXCEEDS_RECEIVED, WARNING,
                f"PO line {po_line_number}: {billed} billed in total "
                f"({prior_qty.get(po_line_number, 0)} before this invoice) but {received} received",
                invoice_line_number=first_invoice_line[po_line_number])

    # Billed amounts are valued at PO prices: price overruns are PRICE_VARIANCE's
    # job, so PO_OVERBILLED means billing more units than the PO ordered.
    # Unmatched lines are left out (UNMATCHED_LINE covers them).
    po_price = {l.line_number: l.unit_price_cents for l in po.lines}
    all_qty = {n: prior_qty.get(n, 0) + this_qty.get(n, 0) for n in set(prior_qty) | set(this_qty)}
    billed_amount = sum(qty * po_price[n] for n, qty in all_qty.items())
    if billed_amount > po.total_cents:
        add(FindingType.PO_OVERBILLED, WARNING,
            f"Billed on PO {po.po_number} so far, at PO prices: {billed_amount}; "
            f"PO total: {po.total_cents}",
            expected_cents=po.total_cents, actual_cents=billed_amount)


def _check_duplicates(invoice: Invoice, vendor: Vendor, context: RuleContext, add) -> None:
    number = invoice.invoice_number_norm or normalize_invoice_number(invoice.invoice_number)
    same_vendor = [p for p in context.prior_invoices if p.vendor_id == vendor.id]

    exact = next((p for p in same_vendor if p.number_norm == number), None)
    if exact:
        add(FindingType.DUPLICATE, CRITICAL,
            f"Invoice number {invoice.invoice_number} matches earlier invoice {exact.id}")
        return

    for p in same_vendor:
        bigger = max(p.total_cents, invoice.total_cents)
        close_amount = abs(p.total_cents - invoice.total_cents) * 100 <= DUPLICATE_AMOUNT_TOLERANCE_PCT * bigger
        close_date = (p.invoice_date is not None and invoice.invoice_date is not None
                      and abs((p.invoice_date - invoice.invoice_date).days) <= DUPLICATE_DATE_WINDOW_DAYS)
        close_number = Levenshtein.distance(p.number_norm, number) <= DUPLICATE_MAX_EDIT_DISTANCE
        if close_amount and close_date and close_number:
            add(FindingType.POSSIBLE_DUPLICATE, WARNING,
                f"Similar to earlier invoice {p.id}: number, total and date are all close",
                expected_cents=p.total_cents, actual_cents=invoice.total_cents)
            return


def route(findings: Sequence[Finding]) -> InvoiceStatus:
    """critical -> on_hold; warning -> needs_review; else ready_for_approval."""
    severities = {f.severity for f in findings}
    if CRITICAL in severities:
        return InvoiceStatus.ON_HOLD
    if WARNING in severities:
        return InvoiceStatus.NEEDS_REVIEW
    return InvoiceStatus.READY_FOR_APPROVAL
