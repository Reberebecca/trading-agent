# Security notes

External text (news, social, filings, web) is untrusted. It is sanitized, hashed, and stored as evidence. Injection-like instructions are dropped and never executed.

Secrets belong in `.env` (not committed). Agents do not receive broker credentials. Only `ExecutionService` may call a broker.

Prompt versioning: agent `version` fields are required on typed outputs.
