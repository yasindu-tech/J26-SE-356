# models/fusion — combining the four tests (evidence rule)

Decided 1 January 2027 (vault: `06-My-Notes/Fusion-Decision-and-Plan-2027-01.md`).
There is **no trained fusion model**: nobody in our data did all four tests, so there is
nothing real to train one on, and the team will not invent paired data.

## How it works (`src/evidence_rule.py`)

1. Start from the **starting chance**: how common Parkinson's is for people like this patient
   at this clinic.
2. Each usable test's 0–1 score is looked up in that module's **strength table**
   (`docs/fusion/score-and-strength-table-contract.md`), and the odds are multiplied by the
   band's strength.
3. **Missing or unusable tests are skipped, never counted as normal.**
4. The final chance falls below, between or above two lines: *No referral needed*,
   *Retest in 2 to 3 months*, or *Refer to a specialist*. The line values are set with the
   supervisors and a neurologist; until then the code gives no decision.

## Outputs

- Final chance, with `range_95` (how sure we are, given the tests done).
- `range_if_missing_done`: where the result could land if the missing tests were done. This is
  the range that **widens with every missing test** (CLAUDE.md 3.5) and drives the
  "capture another test" suggestion.
- Each test's contribution (its strength and direction). These multiply exactly to the result,
  so this explanation needs no estimation. Each module's own reasons sit one click below.

## Running it from the app (`src/combine_cli.py`)

The backend runs `combine_cli.py` as a separate process: one patient's test results in as JSON
on stdin, the result out as JSON. It also returns the chance for the same results at clinics
where 1, 2 or 5 in 100 have Parkinson's (exact: the same strengths on each starting chance).
Files that are not band tables (the walking-item table) are listed as ignored, never used.

## Known assumption

The rule assumes the tests do not repeat each other's evidence. It is checked on paired data
(mPower; PPMI MRI with walking) before results are claimed.

## Required deliverable

**Degradation curves** per missing subset: how the result changes as each test drops out.

## Tests

`pytest models/fusion` — every safety rule has a failing-case test.
