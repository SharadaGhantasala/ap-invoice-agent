"""HTTP API for the AP invoice agent.

Run:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response, UploadFile, status
from pydantic import BaseModel, Field

from app import agent
from app.db import init_db, transaction
from app.models import FindingSeverity, FindingType, InvoiceLine, InvoiceStatus
from app.pipeline import find_by_sha, process_registered_invoice, register_invoice

log = logging.getLogger(__name__)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    UPLOAD_DIR.mkdir(exist_ok=True)
    yield


app = FastAPI(title="AP Invoice Agent", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Request / response bodies
# ---------------------------------------------------------------------------


class UploadResponse(BaseModel):
    invoice_id: str
    status: InvoiceStatus
    duplicate_upload: bool


class InvoiceSummary(BaseModel):
    id: str
    vendor_name: Optional[str]
    invoice_number: str
    total_cents: int
    status: InvoiceStatus
    created_at: datetime


class FindingOut(BaseModel):
    id: str
    rule: FindingType
    severity: FindingSeverity
    message: str
    invoice_line_number: Optional[int]
    expected_cents: Optional[int]
    actual_cents: Optional[int]
    created_at: datetime
    resolved_at: Optional[datetime]
    resolved_by: Optional[str]
    resolution_note: Optional[str]


class ResolveRequest(BaseModel):
    note: str = Field(min_length=1)


class DecisionOut(BaseModel):
    id: str
    from_status: Optional[InvoiceStatus]
    to_status: InvoiceStatus
    decided_by: str
    rationale: Optional[str]
    finding_ids: list[str]
    created_at: datetime
    kind: Literal["proposal", "decision"]  # proposal = suggested by the agent


class RunSummary(BaseModel):
    id: str
    status: str


class InvoiceDetail(BaseModel):
    id: str
    vendor_id: Optional[str]
    vendor_name: Optional[str]
    invoice_number: str
    po_number: Optional[str]
    invoice_date: Optional[date]
    due_date: Optional[date]
    bank_last4: Optional[str]
    remit_email: Optional[str]
    subtotal_cents: int
    tax_cents: int
    shipping_cents: int
    total_cents: int
    status: InvoiceStatus
    source_file: Optional[str]
    file_sha256: Optional[str]
    created_at: datetime
    updated_at: datetime
    lines: list[InvoiceLine]
    findings: list[FindingOut]
    decisions: list[DecisionOut]
    latest_run: Optional[RunSummary]


class RunStarted(BaseModel):
    run_id: str
    status: str


class ToolCallOut(BaseModel):
    seq: int
    tool_name: str
    input: Any
    output: Any
    error: Optional[str]
    latency_ms: Optional[int]


class ProposalOut(BaseModel):
    decision_id: str
    decision: Literal["approve", "reject", "hold"]
    proposed_status: InvoiceStatus
    rationale: Optional[str]
    finding_ids: list[str]
    created_at: datetime


class EmailDraftOut(BaseModel):
    id: str
    to_address: str
    subject: str
    body: str
    status: str
    created_at: datetime


class RunDetail(BaseModel):
    id: str
    invoice_id: Optional[str]
    model: Optional[str]
    status: str
    error: Optional[str]
    steps: int
    input_tokens: int
    output_tokens: int
    started_at: datetime
    finished_at: Optional[datetime]
    question: Optional[str]  # set while status is waiting_for_human
    tool_calls: list[ToolCallOut]
    proposal: Optional[ProposalOut]
    email_drafts: list[EmailDraftOut]


class AnswerRequest(BaseModel):
    answer: str = Field(min_length=1)


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject", "hold"]
    note: Optional[str] = None


DECISION_STATUS = {
    "approve": InvoiceStatus.APPROVED,
    "reject": InvoiceStatus.REJECTED,
    "hold": InvoiceStatus.ON_HOLD,
}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/invoices", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
def upload_invoice(file: UploadFile, background_tasks: BackgroundTasks, response: Response):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "PDF larger than 20 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File is not a PDF")

    sha = hashlib.sha256(data).hexdigest()
    existing = find_by_sha(sha)
    if existing is None:
        # Named by hash: no user-controlled paths, and re-uploads reuse the file.
        path = UPLOAD_DIR / f"{sha}.pdf"
        path.write_bytes(data)
        existing = register_invoice(path)  # still dedupes if a concurrent upload won
    if existing["duplicate_upload"]:
        response.status_code = status.HTTP_200_OK
    else:
        background_tasks.add_task(_process_in_background, existing["invoice_id"])
    return UploadResponse(invoice_id=existing["invoice_id"], status=existing["status"],
                          duplicate_upload=existing["duplicate_upload"])


@app.get("/invoices", response_model=list[InvoiceSummary])
def list_invoices(status: Optional[InvoiceStatus] = None):
    sql = "SELECT id, vendor_name, invoice_number, total_cents, status, created_at FROM invoices"
    params: list = []
    if status is not None:
        sql += " WHERE status = ?"
        params.append(status.value)
    sql += " ORDER BY created_at DESC, rowid DESC"
    with transaction() as conn:
        return [InvoiceSummary(**dict(r)) for r in conn.execute(sql, params)]


@app.get("/invoices/{invoice_id}", response_model=InvoiceDetail)
def get_invoice(invoice_id: str):
    with transaction() as conn:
        return _load_detail(conn, invoice_id)


@app.post("/invoices/{invoice_id}/decision", response_model=InvoiceDetail)
def decide(invoice_id: str, body: DecisionRequest):
    new_status = DECISION_STATUS[body.decision]
    with transaction() as conn:
        row = conn.execute("SELECT status FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Invoice not found")
        if row["status"] == InvoiceStatus.RECEIVED.value:
            raise HTTPException(status.HTTP_409_CONFLICT, "Invoice is still being processed")
        if new_status == InvoiceStatus.APPROVED:
            critical = conn.execute(
                "SELECT id, rule FROM findings "
                "WHERE invoice_id = ? AND severity = ? AND resolved_at IS NULL",
                (invoice_id, FindingSeverity.CRITICAL.value)).fetchall()
            if critical:
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    "Cannot approve: unresolved critical finding(s): "
                    + ", ".join(r["rule"] for r in critical))
        conn.execute("UPDATE invoices SET status = ?, updated_at = ? WHERE id = ?",
                     (new_status.value, datetime.now(timezone.utc).isoformat(), invoice_id))
        conn.execute(
            "INSERT INTO decisions (invoice_id, from_status, to_status, decided_by, rationale, "
            "finding_ids_json) VALUES (?, ?, ?, 'user', ?, '[]')",
            (invoice_id, row["status"], new_status.value, body.note))
        return _load_detail(conn, invoice_id)


@app.post("/findings/{finding_id}/resolve", response_model=FindingOut)
def resolve_finding(finding_id: str, body: ResolveRequest):
    with transaction() as conn:
        row = conn.execute("SELECT resolved_at FROM findings WHERE id = ?", (finding_id,)).fetchone()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Finding not found")
        if row["resolved_at"] is not None:
            raise HTTPException(status.HTTP_409_CONFLICT, "Finding is already resolved")
        conn.execute(
            "UPDATE findings SET resolved_at = ?, resolved_by = 'user', resolution_note = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), body.note, finding_id))
        return FindingOut(**dict(conn.execute("SELECT * FROM findings WHERE id = ?",
                                              (finding_id,)).fetchone()))


@app.post("/invoices/{invoice_id}/runs", response_model=RunStarted,
          status_code=status.HTTP_202_ACCEPTED)
def start_agent_run(invoice_id: str, background_tasks: BackgroundTasks):
    try:
        run_id = agent.create_run(invoice_id)
    except LookupError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Invoice not found")
    except ValueError as e:  # no findings, or a run is already active
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    background_tasks.add_task(_continue_run_in_background, run_id)
    return RunStarted(run_id=run_id, status="running")


@app.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str):
    with transaction() as conn:
        run = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        calls = conn.execute("SELECT * FROM tool_calls WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall()
        proposal = conn.execute("SELECT * FROM decisions WHERE run_id = ? AND decided_by = 'agent' "
                                "ORDER BY rowid DESC LIMIT 1", (run_id,)).fetchone()
        drafts = conn.execute("SELECT * FROM email_drafts WHERE run_id = ? ORDER BY rowid",
                              (run_id,)).fetchall()
    question = None
    if run["status"] == "waiting_for_human":
        pending = [json.loads(c["input_json"]).get("question") for c in calls
                   if c["tool_name"] == "ask_human" and c["output_json"] is None and c["error"] is None]
        question = "\n".join(q for q in pending if q) or None
    return RunDetail(
        **{k: run[k] for k in RunDetail.model_fields if k in run.keys()},
        question=question,
        tool_calls=[ToolCallOut(
            seq=c["seq"], tool_name=c["tool_name"], error=c["error"], latency_ms=c["latency_ms"],
            input=json.loads(c["input_json"]) if c["input_json"] else None,
            output=json.loads(c["output_json"]) if c["output_json"] else None,
        ) for c in calls],
        proposal=ProposalOut(
            decision_id=proposal["id"], decision=STATUS_DECISION[proposal["to_status"]],
            proposed_status=proposal["to_status"], rationale=proposal["rationale"],
            finding_ids=json.loads(proposal["finding_ids_json"] or "[]"),
            created_at=proposal["created_at"],
        ) if proposal else None,
        email_drafts=[EmailDraftOut(**dict(d)) for d in drafts],
    )


@app.post("/runs/{run_id}/answer", response_model=RunStarted, status_code=status.HTTP_202_ACCEPTED)
def answer_run(run_id: str, body: AnswerRequest, background_tasks: BackgroundTasks):
    try:
        agent.answer_run(run_id, body.answer)
    except LookupError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    except ValueError as e:  # not waiting_for_human
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    background_tasks.add_task(_continue_run_in_background, run_id)
    return RunStarted(run_id=run_id, status="running")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

STATUS_DECISION = {status_.value: word for word, status_ in DECISION_STATUS.items()}


def _continue_run_in_background(run_id: str) -> None:
    try:
        agent.continue_run(run_id)
    except Exception:  # the run is already marked failed; just log it
        log.exception("Agent run %s failed", run_id)



def _process_in_background(invoice_id: str) -> None:
    try:
        process_registered_invoice(invoice_id)
    except Exception:  # background task: nothing to return the error to
        log.exception("Processing invoice %s failed", invoice_id)


def _load_detail(conn, invoice_id: str) -> InvoiceDetail:
    row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Invoice not found")
    lines = conn.execute("SELECT * FROM invoice_lines WHERE invoice_id = ? ORDER BY line_number",
                         (invoice_id,)).fetchall()
    findings = conn.execute("SELECT * FROM findings WHERE invoice_id = ? ORDER BY created_at, rowid",
                            (invoice_id,)).fetchall()
    decisions = conn.execute("SELECT * FROM decisions WHERE invoice_id = ? ORDER BY created_at, rowid",
                             (invoice_id,)).fetchall()
    latest_run = conn.execute("SELECT id, status FROM agent_runs WHERE invoice_id = ? "
                              "ORDER BY rowid DESC LIMIT 1", (invoice_id,)).fetchone()
    return InvoiceDetail(
        **{k: row[k] for k in InvoiceDetail.model_fields if k in row.keys()},
        lines=[InvoiceLine(**dict(l)) for l in lines],
        findings=[FindingOut(**dict(f)) for f in findings],
        decisions=[DecisionOut(**dict(d), finding_ids=json.loads(d["finding_ids_json"] or "[]"),
                               kind="proposal" if d["decided_by"] == "agent" else "decision")
                   for d in decisions],
        latest_run=RunSummary(**dict(latest_run)) if latest_run else None,
    )
