"""SQLite storage for the AP invoice agent (plain sqlite3, no ORM).

Conventions:
- Money columns are INTEGER cents and end in ``_cents``.
- Enum fields (statuses, severities, finding types) are stored as TEXT values.
- Dates/timestamps are ISO-8601 TEXT. Booleans are INTEGER 0/1.
- Line tables use (parent_id, line_number) as their primary key, matching the
  line_number field in app/models.py.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DB_PATH = Path(__file__).resolve().parent.parent / "ap.db"

# Default for generated TEXT ids: 32 random hex characters.
_NEW_ID = "(lower(hex(randomblob(16))))"


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open the database with foreign keys on and rows returned as sqlite3.Row.
    DB_PATH is read at call time so tests can point it at a temp file."""
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def transaction(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a connection; commit if the block succeeds, roll back if it raises."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA = f"""
-- Suppliers we pay, including the bank and contact details used for fraud checks.
CREATE TABLE IF NOT EXISTS vendors (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    tax_id              TEXT,
    email               TEXT,
    email_domain        TEXT,
    phone               TEXT,
    address             TEXT,
    bank_account_hash   TEXT,
    bank_last4          TEXT,
    payment_terms_days  INTEGER NOT NULL DEFAULT 30,
    is_active           INTEGER NOT NULL DEFAULT 1
);

-- Purchase orders issued to vendors (header only; lines live in po_lines).
CREATE TABLE IF NOT EXISTS purchase_orders (
    id          TEXT PRIMARY KEY,
    po_number   TEXT NOT NULL UNIQUE,
    vendor_id   TEXT NOT NULL REFERENCES vendors(id),
    order_date  TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open'
);

-- Individual items ordered on a purchase order.
CREATE TABLE IF NOT EXISTS po_lines (
    po_id             TEXT NOT NULL REFERENCES purchase_orders(id) ON DELETE CASCADE,
    line_number       INTEGER NOT NULL,
    sku               TEXT,
    description       TEXT NOT NULL,
    quantity          INTEGER NOT NULL,
    unit_price_cents  INTEGER NOT NULL,
    PRIMARY KEY (po_id, line_number)
);

-- Goods-received records: a delivery against a purchase order.
CREATE TABLE IF NOT EXISTS receipts (
    id             TEXT PRIMARY KEY,
    po_id          TEXT NOT NULL REFERENCES purchase_orders(id),
    received_date  TEXT NOT NULL,
    received_by    TEXT
);

-- Quantities received per PO line in a delivery.
CREATE TABLE IF NOT EXISTS receipt_lines (
    receipt_id         TEXT NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    line_number        INTEGER NOT NULL,
    po_line_number     INTEGER NOT NULL,
    quantity_received  INTEGER NOT NULL,
    PRIMARY KEY (receipt_id, line_number)
);

-- Vendor invoices and where each one is in the processing workflow.
CREATE TABLE IF NOT EXISTS invoices (
    id                   TEXT PRIMARY KEY,
    invoice_number       TEXT NOT NULL,
    invoice_number_norm  TEXT,
    vendor_name          TEXT,  -- as printed on the invoice
    vendor_id            TEXT REFERENCES vendors(id),
    po_number            TEXT,
    invoice_date         TEXT,
    due_date             TEXT,
    bank_account_hash    TEXT,
    bank_last4           TEXT,
    remit_email          TEXT,
    subtotal_cents       INTEGER NOT NULL DEFAULT 0,
    tax_cents            INTEGER NOT NULL DEFAULT 0,
    shipping_cents       INTEGER NOT NULL DEFAULT 0,
    total_cents          INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL DEFAULT 'received',
    source_file          TEXT,
    file_sha256          TEXT UNIQUE,
    created_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Speeds up duplicate-invoice lookups (same vendor + normalized number).
CREATE INDEX IF NOT EXISTS idx_invoices_vendor_number_norm
    ON invoices (vendor_id, invoice_number_norm);

-- Line items billed on an invoice, optionally pointing at the PO line they bill.
CREATE TABLE IF NOT EXISTS invoice_lines (
    invoice_id        TEXT NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    line_number       INTEGER NOT NULL,
    po_line_number    INTEGER,
    sku               TEXT,
    description       TEXT NOT NULL,
    quantity          INTEGER NOT NULL,
    unit_price_cents  INTEGER NOT NULL,
    amount_cents      INTEGER NOT NULL,
    PRIMARY KEY (invoice_id, line_number)
);

-- Problems found by rule checks on an invoice (rule = FindingType value).
CREATE TABLE IF NOT EXISTS findings (
    id                   TEXT PRIMARY KEY DEFAULT {_NEW_ID},
    invoice_id           TEXT NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    rule                 TEXT NOT NULL,
    severity             TEXT NOT NULL,
    message              TEXT NOT NULL,
    invoice_line_number  INTEGER,
    expected_cents       INTEGER,
    actual_cents         INTEGER,
    created_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    resolved_at          TEXT,  -- set when a person resolves the finding
    resolved_by          TEXT,
    resolution_note      TEXT
);

-- One run of the agent processing an invoice.
CREATE TABLE IF NOT EXISTS agent_runs (
    id           TEXT PRIMARY KEY DEFAULT {_NEW_ID},
    invoice_id   TEXT REFERENCES invoices(id) ON DELETE CASCADE,
    model        TEXT,
    status       TEXT NOT NULL DEFAULT 'running',  -- running / waiting_for_human / completed / failed
    error        TEXT,
    messages_json  TEXT,
    steps          INTEGER NOT NULL DEFAULT 0,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    started_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at  TEXT
);

-- Each tool the agent called during a run, in order, with inputs and outputs.
CREATE TABLE IF NOT EXISTS tool_calls (
    id           TEXT PRIMARY KEY DEFAULT {_NEW_ID},
    run_id       TEXT NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    seq          INTEGER NOT NULL,
    tool_name    TEXT NOT NULL,
    input_json   TEXT,
    output_json  TEXT,
    error        TEXT,
    latency_ms   INTEGER,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (run_id, seq)
);

-- Status decisions made on an invoice (by the agent or a person) and why.
CREATE TABLE IF NOT EXISTS decisions (
    id           TEXT PRIMARY KEY DEFAULT {_NEW_ID},
    invoice_id   TEXT NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    run_id       TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
    from_status  TEXT,
    to_status    TEXT NOT NULL,  -- InvoiceStatus value
    decided_by   TEXT NOT NULL,  -- 'agent' or a user id
    rationale    TEXT,
    finding_ids_json  TEXT,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Emails the agent drafted (e.g. asking a vendor to confirm bank details).
CREATE TABLE IF NOT EXISTS email_drafts (
    id          TEXT PRIMARY KEY DEFAULT {_NEW_ID},
    invoice_id  TEXT NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
    run_id      TEXT REFERENCES agent_runs(id) ON DELETE SET NULL,
    to_address  TEXT NOT NULL,
    subject     TEXT NOT NULL,
    body        TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'draft',  -- draft / sent / discarded
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def init_db(db_path: str | Path | None = None) -> None:
    """Create all tables and indexes if they don't already exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()
