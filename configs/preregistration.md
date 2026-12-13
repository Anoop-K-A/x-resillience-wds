# Preregistration

## B1 - Control-rule check module

- Owner: Amal
- Date: 2026-12-13
- Hypothesis: The state-consistency control-rule check detects Dataset04 attacks while producing no false alarms on normal Dataset03 and Dataset04 hours.
- Data: Dataset03 normal data and Dataset04 validation data.
- Exact metric: Per-attack hours flagged and hour-level precision, recall, and F1.
- Success criterion: The module reproduces the prototype rule_check.py results on the same data: Dataset03 false-alarm hours equal the prototype; Dataset04 normal-hour false alarms equal the prototype; per-attack hours flagged equal the prototype; hour-level precision, recall, and F1 equal the prototype.

## B2 - Learned tank-balance check

- Owner: Anoop
- Date: 2026-12-13
- Hypothesis: Tank-balance residuals detect concealment attacks missed by the rule check.
- Data: Fit on Dataset03 first 80%, threshold on Dataset03 last 20% (99.8th percentile), evaluate Dataset04. Test set not used.
- Exact metric: Dataset04 attacks detected; normal-hour false alarms on Dataset04; calibration R2 per tank on the last 20% of Dataset03.
- Definitions: An attack is detected if at least one alarm hour falls inside its window after the 2-consecutive-hour persistence rule. Normal-hour false alarms are alarm hours outside all Dataset04 attack windows, counted after the persistence rule and only from tanks whose calibration R2 >= 0.6. An additional attack is a Dataset04 attack not detected by the rule check, i.e. attack 2 or attack 7.
- Success criterion: >= 1 additional Dataset04 attack detected (beyond the rule check's 5 of 7) AND normal-hour false alarms <= 20.
- Advance declarations: A tank's check is enabled only if its calibration R2 >= 0.6. An alarm needs 2 consecutive hours above threshold.
