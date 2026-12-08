# Acme Corp — Customer SLA & Refund Policy (2026)
Document ID: POL-SLA-2026-V4

## 1. Delivery Delay Compensation Rules
- **Enterprise Tier (`TIER-ENT-01`):** Eligible for a 20% order refund if actual delivery exceeds the promised delivery date by more than 3 calendar days. Maximum automated credit cap: ₹25,000.
- **Pro Tier (`TIER-PRO-02`):** Eligible for a 10% order refund if actual delivery exceeds the promised delivery date by more than 5 calendar days. Maximum automated credit cap: ₹5,000.
- **Standard Tier (`TIER-STD-03`):** Not eligible for cash refunds on late deliveries; eligible only for a ₹250 wallet voucher if delay exceeds 7 calendar days.

## 2. Hard Exclusions & Fraud Guardrails
- **Rule `EXC-901` (Flagged Accounts):** Any customer whose `account_status` is marked as `Flagged` or `Under_Review` is strictly ineligible for automated refunds. Agent must escalate to Risk Ops (`risk-ops@acme.internal`).
- **Rule `EXC-902` (Duplicate Claims):** Orders with status `Refunded` or an existing entry in `refund_ledger` cannot be refunded a second time.
- **Rule `EXC-903` (Force Majeure):** Delays caused by severe weather events tagged `CODE-WX-99` are exempt from SLA payouts.
