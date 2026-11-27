"""Settings for the rules engine and agent."""

import os

from dotenv import load_dotenv

load_dotenv()

# Max % an invoice unit price may differ from the PO unit price before flagging.
PRICE_TOLERANCE_PCT = 2

# Max cents that line/total arithmetic may be off by (allows rounding).
ARITHMETIC_TOLERANCE_CENTS = 1

# Invoices whose totals are within this % of each other count as possible duplicates.
DUPLICATE_AMOUNT_TOLERANCE_PCT = 1

# Invoices dated within this many days of each other count as possible duplicates.
DUPLICATE_DATE_WINDOW_DAYS = 7

# Max edit distance between normalized invoice numbers for a possible duplicate.
DUPLICATE_MAX_EDIT_DISTANCE = 2

# Flag invoices within this % below an approval threshold (possible splitting).
THRESHOLD_SPLITTING_PCT = 3

# Approval limits in cents; 500_000 = $5,000 finance-manager limit.
APPROVAL_THRESHOLDS_CENTS = [500_000]

# Max tool-use steps the agent may take on one invoice.
AGENT_MAX_STEPS = 12

# Max total tokens (input + output) the agent may use on one invoice.
AGENT_MAX_TOKENS_PER_RUN = 50_000

# Claude model the agent uses; override with the LLM_MODEL environment variable.
LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
