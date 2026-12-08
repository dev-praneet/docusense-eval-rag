# Acme Corp — Support Operations & Escalation SOP
Document ID: SOP-OPS-409

## 1. Human-in-the-Loop Approval Matrix
- Refunds under ₹10,000 for `TIER-ENT-01` customers require single-click Tier-1 Team Lead approval in the agent dashboard.
- Refunds between ₹10,001 and ₹25,000 require Senior Operations Manager sign-off (`Approval Code: MGR-LVL-2`).
- Any claim exceeding ₹25,000 must be routed to Finance Director queue `FIN-ESC-01` and cannot be processed via automated ledger write.

## 2. Error & Incident Codes
- **`ERR-DB-504`:** Payment gateway timeout during refund ledger commit. Retry once after 30 seconds; if persistent, log ticket under `INC-PAY-09`.
