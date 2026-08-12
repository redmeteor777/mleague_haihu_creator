---
name: evidence-gated-reporting
description: Validate evidence before reporting implementation status, completion, success, accuracy, match rates, or other quantitative evaluation results in this project. Use for progress reports, Done or conditional-Done decisions, benchmark reports, Ground Truth comparisons, checklist status changes, and retractions of earlier claims.
---

# Evidence-gated reporting

Treat a generated candidate, a valid observation, a validated component, and a completed goal as different states. Never infer a later state from an earlier one.

## Required workflow

1. State the exact claim and its scope before evaluating it.
2. Locate the untouched program artifact that supports the claim. Do not use a manually corrected artifact.
3. Create a claim manifest matching the schema enforced by `scripts/verify_report_claim.py`.
   Generate a starting manifest with `python skills/evidence-gated-reporting/scripts/verify_report_claim.py --print-template <claim-state>`.
4. Record the generating command, artifact SHA-256, provenance fields, acceptance criteria, unresolved defects, and Ground Truth provenance when used.
5. Run:

   `python skills/evidence-gated-reporting/scripts/verify_report_claim.py <manifest.json> --repo-root .`

6. Use affirmative completion, success, accuracy, validation, or match language only when the verifier exits with code 0.
7. If verification fails, report `未検証` or `未達` and list the failed checks. Do not soften a failure into `ほぼ完了`, `実質Done`, or equivalent language.
8. Update project status documents only to the highest state the verifier permits.

## Claim states

- `candidate`: A program emitted a candidate. No correctness claim is allowed.
- `observed`: An untouched automatic artifact exists. No correctness, accuracy, or completion claim is allowed.
- `validated`: Explicit acceptance checks passed for the stated component and scope. This is not goal completion.
- `done`: Every acceptance criterion for the exact goal and scope passed, goal-decision provenance is eligible, and no unresolved item remains.
- `success`: Apply the same requirements as `done`.
- `accuracy`: Report an exact numerator and evaluable denominator against independent, frozen Ground Truth.
- `match`: Apply the same metric and Ground Truth requirements as `accuracy`.

Do not replace these states with ambiguous phrases such as `取れている`, `できている`, or `問題ない`. State what the program emitted and what was independently validated.

## Evidence rules

- Read `manualLabelsUsed`, `automaticEvaluationEligible`, and `goalDecisionEligible` from the artifact through JSON paths declared in the manifest. A claim-author assertion is not a substitute.
- Require `manualLabelsUsed == false` for every reportable automatic result.
- Require `automaticEvaluationEligible == true` for `validated`, `done`, `success`, `accuracy`, and `match`.
- Require `goalDecisionEligible == true` for `done` and `success`.
- Require non-empty acceptance criteria with artifact or test evidence for validated-or-higher claims.
- Require independent Ground Truth that was frozen before generation for accuracy and match claims.
- Report `not_evaluable` separately. Never count it as correct, incorrect, or silently remove it from an unspecified denominator.
- A count match is not a one-to-one event match. A label count is not boundary accuracy. A downstream invariant failure invalidates the upstream Done claim within that scope.
- Diagnostic visual review may explain a failure but cannot satisfy a check or change the artifact used by the verifier.

## Required report format

Include all of the following in a status or evaluation report:

- Claim and exact scope
- State: candidate / observed / validated / done / success / accuracy / match
- Untouched artifact path and SHA-256
- Reproduction command
- Verifier command and PASS/FAIL
- Counts as numerator / denominator / not_evaluable where applicable
- Failed checks and unresolved items
- Goal decision: achieved / not achieved / not eligible

Never hand-copy metrics from console output when a machine-readable artifact can be referenced.

## Retractions and discovered defects

When a later check contradicts an earlier report:

1. Retract the exact earlier claim.
2. State which missing or invalid check allowed it.
3. Record the defect in `docs/haifu_creator/BUG_KNOWLEDGE_BASE.md`.
4. Reopen the corresponding issue or checklist item.
5. Add a regression test or executable gate before re-evaluating it.
