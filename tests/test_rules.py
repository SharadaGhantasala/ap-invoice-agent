"""Tests for app.rules: hand-built objects only (no database, no API)."""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import pytest

from app.config import (
    APPROVAL_THRESHOLDS_CENTS,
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
from app.rules import (
    PriorInvoice,
    RuleContext,
    check_invoice,
    match_vendor,
    normalize_invoice_number,
    route,
)

BANK_HASH = "a" * 64
INVOICE_DATE = date(2026, 9, 1)


# ---------------------------------------------------------------------------
# Builders: the defaults produce a clean invoice with no findings.
# ---------------------------------------------------------------------------


def make_vendor(**kw) -> Vendor:
    return Vendor(**{
        "id": "V1", "name": "Acme Supply Co", "email_domain": "acme.com",
        "bank_account_hash": BANK_HASH, "bank_last4": "1234", **kw,
    })


def make_po(status: POStatus = POStatus.RECEIVED) -> PurchaseOrder:
    # PO total: 10 x 1000 + 4 x 2500 = 20000 cents
    return PurchaseOrder(id="po1", po_number="PO-1", vendor_id="V1", order_date=date(2026, 8, 1),
                         status=status, lines=[
                             POLine(line_number=1, sku="BOLT-1", description="Hex bolts",
                                    quantity=10, unit_price_cents=1000),
                             POLine(line_number=2, sku="GLV-2", description="Nitrile gloves",
                                    quantity=4, unit_price_cents=2500),
                         ])


def make_line(line_number=1, sku="BOLT-1", description="Hex bolts", quantity=5,
              unit_price_cents=1000) -> InvoiceLine:
    return InvoiceLine(line_number=line_number, sku=sku, description=description,
                       quantity=quantity, unit_price_cents=unit_price_cents,
                       amount_cents=quantity * unit_price_cents)


def make_invoice(**kw) -> Invoice:
    lines = kw.pop("lines", [make_line()])
    subtotal = sum(l.amount_cents for l in lines)
    return Invoice(**{
        "id": "inv-new", "invoice_number": "INV-0100", "vendor_name": "Acme Supply Co",
        "po_number": "PO-1", "invoice_date": INVOICE_DATE, "bank_account_hash": BANK_HASH,
        "bank_last4": "1234", "remit_email": "ar@acme.com", "subtotal_cents": subtotal,
        "total_cents": subtotal, "lines": lines, **kw,
    })


def make_context(**kw) -> RuleContext:
    return RuleContext(**{
        "vendor": make_vendor(), "po": make_po(), "received_qty": {1: 10, 2: 4},
        "prior_invoices": [], **kw,
    })


def make_prior(id="inv-old", number_norm="50", total_cents=99999, lines=(), is_duplicate=False,
               invoice_date: Optional[date] = date(2026, 6, 1), po_number="PO-1",
               vendor_id="V1") -> PriorInvoice:
    return PriorInvoice(id=id, vendor_id=vendor_id, po_number=po_number, number_norm=number_norm,
                        invoice_date=invoice_date, total_cents=total_cents, lines=list(lines),
                        is_duplicate=is_duplicate)


def rules_of(findings: list[Finding]) -> list[FindingType]:
    return [f.rule for f in findings]


def only(findings: list[Finding], rule: FindingType) -> Finding:
    matching = [f for f in findings if f.rule == rule]
    assert len(matching) == 1, rules_of(findings)
    return matching[0]


@dataclass
class Problem:  # same shape as app.extraction.ArithmeticProblem
    message: str
    line_index: Optional[int] = None
    expected_cents: Optional[int] = None
    actual_cents: Optional[int] = None


# ---------------------------------------------------------------------------
# normalize_invoice_number
# ---------------------------------------------------------------------------


def test_normalize_prefix_and_zeros_match_bare_number():
    assert normalize_invoice_number("INV-0042") == normalize_invoice_number("42") == "42"


def test_normalize_all_zeros_is_zero_not_empty():
    assert normalize_invoice_number("0") == "0"
    assert normalize_invoice_number("INV-0000") == "0"


def test_normalize_other_formats():
    assert normalize_invoice_number("acm-00042") == "42"
    assert normalize_invoice_number(" inv 12a/7 ") == "12A7"


# ---------------------------------------------------------------------------
# One test per rule
# ---------------------------------------------------------------------------


def test_clean_invoice_has_no_findings():
    findings = check_invoice(make_invoice(), make_context())
    assert findings == []
    assert route(findings) == InvoiceStatus.READY_FOR_APPROVAL


def test_vendor_match_ignores_case_and_whitespace():
    assert match_vendor("  ACME   supply co ", [make_vendor()]).id == "V1"
    assert match_vendor("Acme Supplies", [make_vendor()]) is None


def test_unknown_vendor():
    findings = check_invoice(make_invoice(vendor_name="Nobody LLC"), make_context(vendor=None))
    f = only(findings, FindingType.UNKNOWN_VENDOR)
    assert f.severity == FindingSeverity.WARNING


def test_extraction_failed_skips_remaining_checks():
    # Everything else is wrong too, but only EXTRACTION_FAILED is reported.
    findings = check_invoice(make_invoice(po_number=None), make_context(vendor=None, po=None),
                             arithmetic_problems=[Problem("bad")], extraction_failed=True)
    assert rules_of(findings) == [FindingType.EXTRACTION_FAILED]
    assert findings[0].severity == FindingSeverity.WARNING


def test_each_arithmetic_problem_becomes_a_finding():
    problems = [Problem("line 1 wrong", line_index=1, expected_cents=5000, actual_cents=6000),
                Problem("total wrong", expected_cents=5000, actual_cents=5100)]
    findings = check_invoice(make_invoice(), make_context(), arithmetic_problems=problems)
    assert rules_of(findings) == [FindingType.ARITHMETIC_MISMATCH] * 2
    assert findings[0].invoice_line_number == 1
    assert (findings[0].expected_cents, findings[0].actual_cents) == (5000, 6000)
    assert all(f.severity == FindingSeverity.WARNING for f in findings)


def test_missing_po_number():
    findings = check_invoice(make_invoice(po_number=None), make_context(po=None))
    assert rules_of(findings) == [FindingType.NO_PO]


def test_unknown_po_number():
    findings = check_invoice(make_invoice(po_number="PO-9999"), make_context(po=None))
    assert rules_of(findings) == [FindingType.NO_PO]


@pytest.mark.parametrize("status", [POStatus.CLOSED, POStatus.CANCELLED])
def test_po_closed_or_cancelled(status):
    findings = check_invoice(make_invoice(), make_context(po=make_po(status)))
    assert rules_of(findings) == [FindingType.PO_CLOSED]


def test_unmatched_line():
    extra = make_line(line_number=2, sku="ZZZ-9", description="Mystery item", quantity=1)
    findings = check_invoice(make_invoice(lines=[make_line(), extra]), make_context())
    assert only(findings, FindingType.UNMATCHED_LINE).invoice_line_number == 2


def test_line_matches_by_description_when_sku_missing():
    line = make_line(sku=None, description="  hex   BOLTS ")
    assert check_invoice(make_invoice(lines=[line]), make_context()) == []


def test_price_variance_over_tolerance():
    line = make_line(unit_price_cents=1000 + 10 * PRICE_TOLERANCE_PCT + 1)  # just over
    f = only(check_invoice(make_invoice(lines=[line]), make_context()), FindingType.PRICE_VARIANCE)
    assert (f.expected_cents, f.actual_cents) == (1000, line.unit_price_cents)


def test_price_at_tolerance_is_not_flagged():
    for price in (1000 + 10 * PRICE_TOLERANCE_PCT, 1000 - 10 * PRICE_TOLERANCE_PCT):
        line = make_line(unit_price_cents=price)
        assert FindingType.PRICE_VARIANCE not in rules_of(
            check_invoice(make_invoice(lines=[line]), make_context()))


def test_qty_exceeds_received():
    # 10 ordered, only 6 received, 5 billed before, 5 now.
    prior = make_prior(lines=[make_line(quantity=5)], total_cents=5000)
    findings = check_invoice(make_invoice(), make_context(received_qty={1: 6, 2: 4},
                                                          prior_invoices=[prior]))
    assert rules_of(findings) == [FindingType.QTY_EXCEEDS_RECEIVED]


def test_confirmed_duplicate_not_counted_but_possible_duplicate_is():
    # 10 received; a prior invoice billed 8. This invoice bills 5.
    prior_lines = [make_line(quantity=8)]
    confirmed = make_prior(lines=prior_lines, total_cents=8000, is_duplicate=True)
    possible = make_prior(lines=prior_lines, total_cents=8000, is_duplicate=False)

    ignored = check_invoice(make_invoice(), make_context(prior_invoices=[confirmed]))
    assert FindingType.QTY_EXCEEDS_RECEIVED not in rules_of(ignored)

    counted = check_invoice(make_invoice(), make_context(prior_invoices=[possible]))
    assert FindingType.QTY_EXCEEDS_RECEIVED in rules_of(counted)


def test_po_overbilled_when_more_units_billed_than_ordered():
    # PO total 20000 (10 x 1000 + 4 x 2500). Prior billed everything; this bills 5 more of line 1.
    prior = make_prior(lines=[make_line(quantity=10),
                              make_line(line_number=2, sku="GLV-2", description="Nitrile gloves",
                                        quantity=4, unit_price_cents=2500)], total_cents=20000)
    findings = check_invoice(make_invoice(), make_context(received_qty={1: 20, 2: 4},
                                                          prior_invoices=[prior]))
    f = only(findings, FindingType.PO_OVERBILLED)
    assert (f.expected_cents, f.actual_cents) == (20000, 25000)


def test_po_overbilled_values_lines_at_po_prices():
    # A price overrun pushes money over the PO total, but that is PRICE_VARIANCE's job.
    line = make_line(quantity=10, unit_price_cents=3000)
    findings = check_invoice(make_invoice(lines=[line]), make_context())
    assert rules_of(findings) == [FindingType.PRICE_VARIANCE]


def test_po_overbilled_ignores_confirmed_duplicates():
    prior = make_prior(lines=[make_line(quantity=10),
                              make_line(line_number=2, sku="GLV-2", description="Nitrile gloves",
                                        quantity=4, unit_price_cents=2500)], total_cents=20000,
                       is_duplicate=True)
    assert check_invoice(make_invoice(), make_context(prior_invoices=[prior])) == []


def test_duplicate_same_normalized_number():
    prior = make_prior(number_norm=normalize_invoice_number("100"), po_number="PO-OTHER")
    f = only(check_invoice(make_invoice(invoice_number="INV-0100"),
                           make_context(prior_invoices=[prior])), FindingType.DUPLICATE)
    assert f.severity == FindingSeverity.CRITICAL


def test_duplicate_skips_its_own_billing_checks():
    # The original billed all 10 received; the duplicate re-bills 5. Only DUPLICATE is reported.
    prior = make_prior(number_norm="100", lines=[make_line(quantity=10)], total_cents=10000)
    findings = check_invoice(make_invoice(), make_context(prior_invoices=[prior]))
    assert rules_of(findings) == [FindingType.DUPLICATE]


def test_duplicate_needs_same_vendor():
    prior = make_prior(number_norm="100", vendor_id="V2", po_number="PO-OTHER")
    assert check_invoice(make_invoice(), make_context(prior_invoices=[prior])) == []


def _near_miss_prior(number: str, **kw) -> PriorInvoice:
    """Same total and date as make_invoice(), on another PO so billing is unaffected."""
    return make_prior(number_norm=number, total_cents=5000, invoice_date=INVOICE_DATE,
                      po_number="PO-OTHER", **kw)


def test_possible_duplicate_at_edit_distance_limit_flags_and_one_over_does_not():
    base = "9000000"
    at_limit = base[:-DUPLICATE_MAX_EDIT_DISTANCE] + "1" * DUPLICATE_MAX_EDIT_DISTANCE
    over = base[:-(DUPLICATE_MAX_EDIT_DISTANCE + 1)] + "1" * (DUPLICATE_MAX_EDIT_DISTANCE + 1)
    invoice = make_invoice(invoice_number=base)

    flagged = check_invoice(invoice, make_context(prior_invoices=[_near_miss_prior(at_limit)]))
    assert rules_of(flagged) == [FindingType.POSSIBLE_DUPLICATE]
    assert flagged[0].severity == FindingSeverity.WARNING

    assert check_invoice(invoice, make_context(prior_invoices=[_near_miss_prior(over)])) == []


def test_possible_duplicate_needs_close_amount_and_date():
    invoice = make_invoice(invoice_number="9000000")
    far_amount = make_prior(number_norm="9000001", total_cents=9000, invoice_date=INVOICE_DATE,
                            po_number="PO-OTHER")
    far_date = make_prior(number_norm="9000001", total_cents=5000,
                          invoice_date=INVOICE_DATE - timedelta(days=30), po_number="PO-OTHER")
    assert check_invoice(invoice, make_context(prior_invoices=[far_amount, far_date])) == []


def test_bank_change_is_critical_and_routes_on_hold():
    findings = check_invoice(make_invoice(bank_account_hash="b" * 64, bank_last4="9999"),
                             make_context())
    f = only(findings, FindingType.BANK_CHANGE)
    assert f.severity == FindingSeverity.CRITICAL
    assert route(findings) == InvoiceStatus.ON_HOLD


def test_remit_domain_mismatch():
    findings = check_invoice(make_invoice(remit_email="pay@acme-payments.net"), make_context())
    assert rules_of(findings) == [FindingType.REMIT_DOMAIN_MISMATCH]


def test_remit_domain_match_ignores_case():
    assert check_invoice(make_invoice(remit_email="AR@ACME.COM"), make_context()) == []


def test_threshold_splitting_is_info_and_routes_ready_for_approval():
    limit = APPROVAL_THRESHOLDS_CENTS[0]
    just_under = limit - 1
    findings = check_invoice(make_invoice(total_cents=just_under), make_context())
    f = only(findings, FindingType.THRESHOLD_SPLITTING)
    assert f.severity == FindingSeverity.INFO
    assert route(findings) == InvoiceStatus.READY_FOR_APPROVAL


def test_threshold_splitting_band_edges():
    limit = APPROVAL_THRESHOLDS_CENTS[0]
    band_start = limit * (100 - THRESHOLD_SPLITTING_PCT) // 100
    for total, flagged in [(band_start, True), (band_start - 1, False), (limit, False)]:
        findings = check_invoice(make_invoice(total_cents=total), make_context())
        assert (FindingType.THRESHOLD_SPLITTING in rules_of(findings)) is flagged, total


# ---------------------------------------------------------------------------
# route
# ---------------------------------------------------------------------------


def _finding(severity: FindingSeverity) -> Finding:
    return Finding(invoice_id="x", rule=FindingType.NO_PO, severity=severity, message="m")


def test_route_warning_needs_review():
    assert route([_finding(FindingSeverity.INFO), _finding(FindingSeverity.WARNING)]) \
        == InvoiceStatus.NEEDS_REVIEW


def test_route_critical_beats_warning():
    assert route([_finding(FindingSeverity.WARNING), _finding(FindingSeverity.CRITICAL)]) \
        == InvoiceStatus.ON_HOLD


def test_route_no_findings_ready():
    assert route([]) == InvoiceStatus.READY_FOR_APPROVAL
