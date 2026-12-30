# Resume an interrupted test

For a frozen run on a local macOS or Linux filesystem, keep the same simulator, dependencies and task implementation. Use the original run directory.

```sh
export PYTHONPATH="$PWD/src"  # Skip if Trinkle is installed
python3 -m trinkle test examples.catch:task --run output/catch --resume
```

In Python, call `run_test(task, out="output/catch", resume=True)`. The first test starts without `--resume`. A completed run cannot be tested again. Recovery also works if an automatic test at the end of `optimize` stops after reserving its cases.

Trinkle locks the run, records the original draw in `test.sqlite` and publishes it in `freeze.json`. It commits each ordered baseline and selected result, including failures and invalid actions. Identical policies share one evaluation. Recovery verifies the policy files, plan, task declaration, summary, draw and recorded results before continuing. Only uncommitted work can run again. A killed process releases the lock.

Keep the run directory intact. The checks detect accidental edits and corruption. They cannot authenticate a rewritten directory or detect changes to your simulator code. Runs created before the ledger was introduced cannot resume.
