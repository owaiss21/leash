# results/

Benchmark outputs written by `make eval`: `metrics.json`, `summary.md` and the
plots referenced by the README. Every file here comes from an actual run.

If `metrics.json` is missing, no benchmark run has been committed yet. Generate the
results on a GPU machine:

```bash
make models traces train eval
```
