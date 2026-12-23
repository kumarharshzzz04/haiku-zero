---
name: Bug report
about: Something in the repo does not do what the README/report says
labels: bug
---

**What you ran** (exact command, e.g. `make test`, `python -m backend.server`, `run.bat`):

```
<command>
```

**Environment** (OS, Python version, `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`):

**What happened** (paste the error or the wrong output):

**What the README/report promised** (which section):

**Machine context** — note that `checkpoints/`, `data/` and `tokenizer.json` are
not in git: a fresh clone has no model, and most "no such file" errors are that.
`run.bat`/`train.bat` rebuild them; the manual commands are in docs/RUNBOOK.md §2.
