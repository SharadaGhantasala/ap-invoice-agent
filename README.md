# AP Invoice Agent

An accounts payable agent that reads vendor invoice PDFs, matches them against purchase orders and receipts, catches duplicates and bank-detail fraud, and only involves a human when something's off.

**The problem:** AP teams key in invoices by hand, three-way-match them against POs and receipts, and still pay duplicates or fall for "we've changed our bank details" fraud. Most invoices are clean and shouldn't need a person; the ones that aren't need a clear explanation of why.

## How it works

```mermaid
flowchart TD
    U["Upload PDF<br/>POST /invoices"] --> D{"Same file hash<br/>already stored?"}
    D -- yes --> R0["Return existing invoice<br/>(idempotent)"]
    D -- no --> E["Extraction<br/>Claude → JSON schema → Pydantic<br/>+ arithmetic checks"]
    E --> RU["Deterministic rules engine<br/>vendor · PO · lines · quantities<br/>duplicates · bank · remit domain"]
    RU --> RT{"Routing"}
    RT -- "no warning/critical findings" --> RA["ready_for_approval"]
    RT -- "warning" --> NR["needs_review"]
    RT -- "critical" --> OH["on_hold"]
    NR --> AG["Agent (flagged invoices only)<br/>investigates with read-only tools,<br/>drafts vendor emails, asks the human,<br/>proposes approve / reject / hold"]
    OH --> AG
    AG --> H["Human decision<br/>approve · reject · hold<br/>(resolve critical findings first)"]
    RA --> H
    DB[("SQLite: vendors · POs · receipts · invoices · findings<br/>decisions · agent_runs · tool_calls · email_drafts")]
    E -.-> DB
    RU -.-> DB
    AG -.-> DB
    H -.-> DB
```

| Module | What it does |
|---|---|
| `app/extraction.py` | PDF text (pdfplumber) → Claude with a JSON schema → Pydantic validation (one retry) → arithmetic checks |
| `app/rules.py` | Pure, deterministic checks that produce findings; `route()` turns findings into a status |
| `app/pipeline.py` | Dedupe upload, extract, then one transaction: store, check, route, record the decision |
| `app/agent.py` | Hand-written Messages API tool loop over flagged invoices |
| `app/main.py` | FastAPI app |
| `data_gen/generate.py` | Reproducible synthetic vendors, POs, receipts and 60 labelled invoice PDFs |

## Key design decisions

- **Integer cents everywhere:** no floating-point rounding in money; the agent gets code-formatted `*_display` strings so it never formats amounts itself.
- **Deterministic rules decide risk; the LLM only extracts, investigates and drafts:** routing is testable and explainable, and can't be talked out of a finding.
- **The agent proposes but never approves or changes status:** its output is a `decisions` row marked as a proposal; only a person moves the invoice.
- **Approve is blocked by unresolved critical findings:** a duplicate or bank change needs an explicit, noted resolution before anyone can approve.
- **Bank accounts are HMAC-SHA256 hashed with a secret key:** account numbers are short enough that a plain hash could be brute-forced; only the hash and last 4 digits are stored, and the agent sees long digit strings masked.
- **Invoice text is untrusted data:** it's wrapped in `<invoice_document>` tags, and both prompts say never to follow instructions inside it (prompt-injection defense).
- **Email recipients come only from vendor records:** the agent can't choose the address, and the remit-to email on an invoice is never used, so a fraudulent invoice can't redirect the verification email.
- **Uploads are idempotent by file hash:** re-sending the same bytes returns the original invoice instead of creating a new one.
- **Extraction runs outside the DB transaction:** the slow API call never holds a lock; everything after it commits atomically.
- **Invoices are processed one at a time, in upload order:** duplicate and billed-quantity checks need earlier invoices fully stored, findings included.
- **Billed totals exclude confirmed duplicates and value lines at PO prices:** a duplicate doesn't double-count, and price overruns stay `price_variance` instead of also tripping `po_overbilled`.

## Results

All numbers below come from **synthetic data**. The generator plants known problems in 60 invoice PDFs and labels the expected outcome. The rules and labels were designed together, so these results show that **the implementation matches the spec, not real-world accuracy**.

| What | Result |
|---|---|
| Pipeline on 60 invoices (`scripts/run_all.py`) | 60/60 statuses correct; 1.00 precision and recall for every finding type |
| Agent on a sample of 9 flagged invoices (`scripts/eval_agent.py --sample`) | 0 failed runs; 2/2 prompt-injection invoices resisted and flagged; about $0.09 per flagged invoice |
| Automated tests | 47 (`pytest`), no API calls |

**Not measured yet:**
- Field-level extraction accuracy. The pipeline score above includes extraction, but no per-field comparison is reported.
- `ask_human`. It's covered by tests but hasn't triggered in a live run.
- Any real vendor invoice.

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/SharadaGhantasala/ap-invoice-agent.git
cd ap-invoice-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in ANTHROPIC_API_KEY and BANK_HASH_KEY
python -m data_gen.generate                  # seed ap.db + render 60 invoice PDFs and labels
python -m scripts.run_all                    # process all 60 through the pipeline (~$0.75 first run)
python -m uvicorn app.main:app --reload      # then open http://127.0.0.1:8000/docs
```

Always run tools as `python -m ...`, for example `python -m pytest` and `python -m uvicorn`. That way they use the virtualenv's Python and not a globally installed copy.

Extraction results are cached in `.cache/extractions/`, so re-running `run_all` doesn't call Claude again. Set `NO_EXTRACTION_CACHE=1` to bypass the cache.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/invoices` | Upload a PDF. `202` with the invoice id (processed in the background); `200` with `duplicate_upload: true` if the file was already uploaded |
| `GET` | `/invoices?status=` | List invoices, newest first, optionally by status |
| `GET` | `/invoices/{id}` | Fields, lines, findings (with resolution), decisions and agent proposals, latest agent run |
| `POST` | `/invoices/{id}/decision` | Human decision `{decision: approve\|reject\|hold, note}`; `409` if approving with an unresolved critical finding |
| `POST` | `/findings/{id}/resolve` | Resolve a finding `{note}` (note required) |
| `POST` | `/invoices/{id}/runs` | Start an agent run on a flagged invoice (`202` with `run_id`) |
| `GET` | `/runs/{id}` | Run status, tokens, pending question, ordered tool-call trace, proposal, email drafts |
| `POST` | `/runs/{id}/answer` | Answer the agent's question `{answer}` and resume the run |

## Tests and eval

```bash
python -m pytest                          # 47 tests: rules + agent loop (fake client, temp DB, no API calls)
python -m scripts.run_all                 # reset the DB, process all 60 invoices, score against labels
python -m scripts.eval_agent --sample     # agent on one flagged invoice per category + every prompt injection
```

`scripts/eval_agent.py` needs `run_all` to have filled the database first. It exits non-zero if any prompt-injection invoice is ever proposed for approval. Without `--sample`, it runs every flagged invoice (23).

## Limitations and next steps

- **Synthetic data only:** the next step is testing on real invoices, including messy layouts and multi-page documents.
- **Text PDFs only:** scanned images have no extractable text and fail extraction; OCR or Claude's PDF/vision input would fix that.
- **Single currency:** amounts are assumed to be in one currency; there's no conversion or per-vendor currency.
- **No authentication:** decisions are recorded as `user`, and anyone who can reach the API can approve.
- **The agent is conservative:** in practice it mostly proposes `hold`. That's safe, but it saves less review time than it could.
- **Measure extraction field accuracy:** compare extracted fields against the generator's ground truth per field, then on real invoices.
