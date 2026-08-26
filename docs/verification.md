# Verification

Before publishing a source revision, run:

```bash
python -m compileall -q src tests
pytest -q
git diff --check
```

Release checks should ensure that preference-policy scorer/pair-mining modules, iterative ReST stopping logic, internal filesystem paths, checkpoint files and deployment-specific candidate selection code are absent.
