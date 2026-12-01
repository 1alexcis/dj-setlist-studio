# Run or inspect the broader model comparison

Open **LAB_NOTEBOOK.ipynb → section 13 → Run All** in VS Code to see the saved
comparison, fresh-song results, figures and interpretation. This does not retrain
or download anything. The original test report and slide deck remain frozen;
`presentation/model-comparison/` holds the new presentation addendum.

## Reproduce from a machine without the local caches

Use the repository virtual environment. Model weights and audio stay in ignored
local directories. The initial pilot must first be collected from its pinned
snapshot as described in `research/RUNNING.md`.

```sh
.venv/bin/python -m pip install -r research/requirements-benchmark.txt
.venv/bin/python research/download_broad_models.py
.venv/bin/python research/collect_audit_cohort.py
.venv/bin/python research/prepare_broad_references.py
for encoder in mert95 clmr panns10 panns6_native; do
  .venv/bin/python research/extract_broad_embeddings.py --encoder "$encoder" --device auto
done
.venv/bin/python research/profile_broad_models.py
.venv/bin/python research/benchmark_broad_models.py --select
# A frozen selection.json now exists, before any fresh-song score is computed.
.venv/bin/python research/benchmark_broad_models.py --audit
.venv/bin/python research/report_broad_benchmark.py
.venv/bin/python research/build_lab_notebook.py
.venv/bin/python research/execute_lab.py
```

The older trained models are local prerequisites for the existing-model references.
Reproduce their timestamped experiments first on another machine. The saved
metrics, charts and notebook can be inspected without those checkpoints.
`--device auto` uses Apple's GPU when accessible, otherwise CPU. CPU MERT inference
is much slower. Downloads and caches are resumable and checksum-verified.

## What is fixed

- Original 800 training songs and 105 descriptive validation songs; original
  95-song test excluded from extraction, new comparisons and the demo.
- Three stratified artist-group CV folds. All preprocessing is refit per fold.
- Seven frozen representation/pooling choices, each with three fixed transforms;
  handcrafted and incumbent references; three blends; two supervised controls.
- One preselected audio candidate and one separately labeled supervised control.
- New audit IDs, exact hashes and lexical artist exclusions recorded before scores.
- Equal genre weight in the primary score; query-weighted metrics also reported.

The code refuses a second selection after the local audit-consumed marker exists.
Do not delete that marker to tune again. The saved `selection.json`, code hashes,
fold IDs and `per_query.json` support inspection and aggregate verification.
Another tuning round needs a newly separated cohort.

## Interpretation

P@10 is the fraction of ten recommendations sharing the assigned source genre
family. mAP@10 also rewards placing matches earlier. Macro mAP@10 averages the
eight genre scores equally. Multi-label overlap P@10 accepts any shared family
and is reported separately. These are not classification accuracy or listener
approval rates. A large encoder can improve this proxy while still recommending
songs a listener dislikes.

The report keeps supervised genre-metric learning separate from label-free
embedding transforms. Genre labels are nevertheless used to select every model
on training CV. External pretraining overlap is unknown; no best-possible claim
is justified. See `BENCHMARK_RESEARCH.md` for primary sources and future directions.
