# Contributing

For a code change, keep the core implementation independent of torch, run `python -m pytest -q` and `python reproduce.py`, and describe the input shapes and versions you tested. The archive is immutable reference data. A new evaluation belongs under `runs/`.

For a numerical discrepancy, include the table, comparison, frame identifier, hardware, versions, seed, filter setting, achieved removal rate and mask hash. Compare the same frame IDs first. If masks agree but scores differ, compare the paired deltas and clustering settings.

Please keep model weights, dataset files, local absolute paths and personal credentials out of issue reports and commits.
