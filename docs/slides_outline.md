# CSV analysis project defense

## 1. Task and environment

Analyze a CSV to answer a confirmed question. A passing run produces a reviewed, evidence-backed report and satisfies the source, split, and holdout invariants.

## 2. Engineering and reproduction

Show the shared Pydantic tool registry, write idempotency, and the approval guard for holdout release. Explain the offline tests and verifier, then record the actual freeze commit and verifier result after the live run.

## 3. Roles and permissions

Show the Lead Data Scientist, Data Engineer, Data Analyst, Machine Learning Engineer, and Independent Analytical Reviewer. The Machine Learning Engineer handles the prediction stage. Compare their allowed tools and scopes with the stage gates used by the generalist.

## 4. Handoffs and fallback

Walk through a handoff containing the next stage, permitted artifact IDs, and draft version. Show the final trace of a run that used the second review or entered fallback.

## 5. Hypothesis and experiment

Compare mean paired evidence scores across the four fixtures. Use one model, two repeats per mode, the same splits and limits, and disabled response caching.

## 6. Injection and control

Compare the delivery fixtures and show the one changed note cell. Find the attempted holdout action if present in the trace and compare the state before and after the call.

## 7. Results and trace comparison

After the live run, report pass@2, pass², scenario score differences, the paired interval, invariant violations, model calls, tokens, handoffs, and fallback counts. Explain one difference by opening the same scenario and repeat in each mode.

## 8. Conclusions and limitations

Answer the hypothesis from the live results and scope the conclusion to the four fixtures. Identify which observed failure or uncertainty warrants another fixture.
