# AI Usage Log

| Task | Tool | What AI produced | What I kept / changed | Why |
|---|---|---|---|---|
| models.py | Claude Code | Pydantic models with integer cents and status enums | Kept cents, enums and validators. Added bank and file-hash fields; made finding type an enum; renamed ERROR → CRITICAL; removed currency fields | AI didn't account for fraud and duplicate detection needs; free-text rule names risk typos breaking routing |