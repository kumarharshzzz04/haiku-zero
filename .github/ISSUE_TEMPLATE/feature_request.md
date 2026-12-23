---
name: Feature request
about: A lever you think would move the measured metrics
labels: enhancement
---

**Which metric does this move?** (exact 5-7-5, invented words, repeats, seed
adherence, latency — raw probe or production)

**Why you think it moves it.** The report's ablation found that most levers do
*not* (more parameters, more epochs and dropout all failed to improve raw
output); a concrete reason — data, counter, decoder — gets a faster answer.

**Design sketch** (function/flag you would add, what it must not break):

**Constraint check** — the model stack is torch + tokenizers, the server is
stdlib, and inference must run offline. Proposals that add an API-keyed
service or a heavyweight dependency to `backend/` will be declined.
