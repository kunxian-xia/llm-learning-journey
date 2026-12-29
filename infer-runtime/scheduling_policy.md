# Scheduling liveness and fairness

This document defines the guarantees required of any policy that selects, admits, or preempts generation requests.
It is implementation-independent: a policy may change its ordering or bookkeeping, but must preserve these guarantees.

## Liveness

An accepted request that remains runnable must not be postponed forever by scheduling decisions. The policy must
continue giving it opportunities to make progress, even when other requests keep arriving or are cheaper to run.

This is a scheduling guarantee, not a wall-clock deadline. It assumes model calls continue to complete and the request
remains valid and runnable. A request may be terminated if its next required operation cannot fit even when considered
alone under the configured limits, or if it is cancelled or otherwise fails.

## Fairness

The policy must avoid starvation at both stages of scheduling:

- A waiting request must eventually get an opportunity to enter the running set when it remains admissible.
- A runnable request in the running set must eventually get an opportunity to run its next step.
- Workload cost or arrival of newer requests must not permanently prevent an older eligible request from progressing.

Fairness does not require equal throughput, equal service time, strict FIFO ordering, or a fixed latency bound. Policies
may prioritize throughput or lower-cost work while ensuring deferred requests continue to gain priority or otherwise
receive progress opportunities.

## Policy changes

Changes to candidate ordering, batch construction, admission, preemption, or eviction must be reviewed against these
requirements. Tests should cover that a request deferred by capacity or batch limits eventually progresses when it
remains runnable and resources become available. Tests should also distinguish temporary contention from work that
cannot fit on its own.
