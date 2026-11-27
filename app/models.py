"""Domain models for the AP invoice agent.

All monetary amounts are stored as integer cents (e.g. $12.34 -> 1234) to avoid
floating-point rounding errors. Field names ending in ``_cents`` hold money.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Cents = int  # alias for readability: an integer number of cents


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class _Base(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        validate_assignment=True,
        use_enum_values=False,
    )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class InvoiceStatus(str, Enum):
    RECEIVED = "received"
    EXTRACTED = "extracted"
    CHECKED = "checked"
    READY_FOR_APPROVAL = "ready_for_approval"
    NEEDS_REVIEW = "needs_review"
    ON_HOLD = "on_hold"
    APPROVED = "approved"
    REJECTED = "rejected"


class POStatus(str, Enum):
    OPEN = "open"
    PARTIALLY_RECEIVED = "partially_received"
    RECEIVED = "received"
    CLOSED = "closed"
    CANCELLED = "cancelled"


class FindingSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class FindingType(str, Enum):
    DUPLICATE = "duplicate"
    POSSIBLE_DUPLICATE = "possible_duplicate"
    PRICE_VARIANCE = "price_variance"
    QTY_EXCEEDS_RECEIVED = "qty_exceeds_received"
    PO_OVERBILLED = "po_overbilled"
    NO_PO = "no_po"
    PO_CLOSED = "po_closed"
    UNMATCHED_LINE = "unmatched_line"
    BANK_CHANGE = "bank_change"
    REMIT_DOMAIN_MISMATCH = "remit_domain_mismatch"
    THRESHOLD_SPLITTING = "threshold_splitting"
    EXTRACTION_FAILED = "extraction_failed"
    ARITHMETIC_MISMATCH = "arithmetic_mismatch"
    UNKNOWN_VENDOR = "unknown_vendor"


# ---------------------------------------------------------------------------
# Vendor
# ---------------------------------------------------------------------------


class Vendor(_Base):
    id: str
    name: str = Field(min_length=1)
    tax_id: Optional[str] = None
    email: Optional[str] = None
    email_domain: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    bank_account_hash: Optional[str] = None  # hash of full account number; never store raw
    bank_last4: Optional[str] = Field(default=None, pattern=r"^\d{4}$")
    payment_terms_days: int = Field(default=30, ge=0)
    is_active: bool = True


# ---------------------------------------------------------------------------
# Purchase orders
# ---------------------------------------------------------------------------


class POLine(_Base):
    line_number: int = Field(ge=1)
    sku: Optional[str] = None
    description: str
    quantity: int = Field(gt=0)
    unit_price_cents: Cents = Field(ge=0)

    @property
    def amount_cents(self) -> Cents:
        return self.quantity * self.unit_price_cents


class PurchaseOrder(_Base):
    id: str
    po_number: str
    vendor_id: str
    order_date: date
    status: POStatus = POStatus.OPEN
    lines: list[POLine] = Field(default_factory=list)

    @property
    def total_cents(self) -> Cents:
        return sum(line.amount_cents for line in self.lines)

    @model_validator(mode="after")
    def _unique_line_numbers(self) -> "PurchaseOrder":
        _check_unique_line_numbers(self.lines)
        return self


# ---------------------------------------------------------------------------
# Receipts (goods received)
# ---------------------------------------------------------------------------


class ReceiptLine(_Base):
    line_number: int = Field(ge=1)
    po_line_number: int = Field(ge=1)
    quantity_received: int = Field(ge=0)


class Receipt(_Base):
    id: str
    po_id: str
    received_date: date
    received_by: Optional[str] = None
    lines: list[ReceiptLine] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_line_numbers(self) -> "Receipt":
        _check_unique_line_numbers(self.lines)
        return self


# ---------------------------------------------------------------------------
# Invoices
# ---------------------------------------------------------------------------


class InvoiceLine(_Base):
    line_number: int = Field(ge=1)
    po_line_number: Optional[int] = Field(default=None, ge=1)
    sku: Optional[str] = None
    description: str
    quantity: int = Field(gt=0)
    unit_price_cents: Cents = Field(ge=0)
    amount_cents: Cents = Field(ge=0)


class Invoice(_Base):
    id: str
    invoice_number: str
    invoice_number_norm: Optional[str] = None  # normalized for duplicate detection
    vendor_name: Optional[str] = None  # as printed on the invoice
    vendor_id: Optional[str] = None  # may be unknown until extraction/matching
    po_number: Optional[str] = None
    invoice_date: Optional[date] = None
    due_date: Optional[date] = None
    bank_account_hash: Optional[str] = None
    bank_last4: Optional[str] = Field(default=None, pattern=r"^\d{4}$")
    remit_email: Optional[str] = None
    subtotal_cents: Cents = Field(default=0, ge=0)
    tax_cents: Cents = Field(default=0, ge=0)
    shipping_cents: Cents = Field(default=0, ge=0)
    total_cents: Cents = Field(default=0, ge=0)
    status: InvoiceStatus = InvoiceStatus.RECEIVED
    source_file: Optional[str] = None
    file_sha256: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    lines: list[InvoiceLine] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    @property
    def lines_total_cents(self) -> Cents:
        return sum(line.amount_cents for line in self.lines)

    @model_validator(mode="after")
    def _unique_line_numbers(self) -> "Invoice":
        _check_unique_line_numbers(self.lines)
        return self


# ---------------------------------------------------------------------------
# Findings (results of rule checks on an invoice)
# ---------------------------------------------------------------------------


class Finding(_Base):
    id: Optional[str] = None
    invoice_id: str
    rule: FindingType  # which check produced this finding
    severity: FindingSeverity
    message: str
    invoice_line_number: Optional[int] = Field(default=None, ge=1)
    expected_cents: Optional[Cents] = None
    actual_cents: Optional[Cents] = None
    created_at: datetime = Field(default_factory=_utcnow)
    resolved_at: Optional[datetime] = None
    resolved_by: Optional[str] = None
    resolution_note: Optional[str] = None

    @property
    def variance_cents(self) -> Optional[Cents]:
        if self.expected_cents is None or self.actual_cents is None:
            return None
        return self.actual_cents - self.expected_cents


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_unique_line_numbers(lines: list) -> None:
    seen: set[int] = set()
    for line in lines:
        if line.line_number in seen:
            raise ValueError(f"duplicate line_number: {line.line_number}")
        seen.add(line.line_number)
