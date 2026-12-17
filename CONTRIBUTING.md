# Contributing

- Keep the zero-dependency rule: standard library only.
- Every solver change needs a test against an exact answer (brute
  force, known eigenvalue, or closed-form probability) where one
  exists.
- Run `python -m pytest tests -q` and `python scripts/benchmark.py`
  before proposing changes; quote measured numbers, not estimates.
- Document failure modes for new features in
  `docs/FAILURE_MODES.md`.
