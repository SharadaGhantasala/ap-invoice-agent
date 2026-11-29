"""Keyed hashing for bank account numbers.

A plain SHA-256 of an account number can be reversed by brute force: account
numbers are short digit strings. HMAC-SHA256 with a secret key (BANK_HASH_KEY
in .env) can't be, without the key. Every hash that is compared (vendor on
file vs. invoice) must come from this function with the same key.
"""

import hashlib
import hmac
import os

from dotenv import load_dotenv

load_dotenv()


def hash_bank_account(account_number: str) -> str:
    """HMAC-SHA256 of the account number, hex-encoded. Raises if BANK_HASH_KEY is unset."""
    key = os.environ.get("BANK_HASH_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "BANK_HASH_KEY is not set. Add a long random secret to .env, e.g. the output of "
            "`python -c \"import secrets; print(secrets.token_hex(32))\"`. Changing it later "
            "invalidates every stored bank account hash."
        )
    return hmac.new(key.encode(), account_number.encode(), hashlib.sha256).hexdigest()
