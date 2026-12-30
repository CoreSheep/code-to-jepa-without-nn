# Does a learned search strategy transfer?

This is a secondary comparison on the [Drift task](memory-protocol.md).
Commit the design before running it. Run the following from the repository root.

```sh
PYTHONPATH=src python3.12 -S -m validation.memory_transfer --out output/memory-transfer
```

Use 12 independent source runs and keep every preset, even if its strategy never
changed. Starting at split seed 3001, use alternating source and destination
plans. Before scoring, reject a plan if any validation group was allocated in
another block or in the primary comparison. Use the same rule for subsequent
plans. Training groups can recur between independent blocks. Exclude **all**
source groups from the corresponding destination, including unused confirmation
batches. Drift groups four seeds into the same physical start.

Each source runs adaptive memory with four probe calls. Freeze its two strategy
choices before validation, with no final test. Feed both destinations the same
source digest, task revision, initial policy, team, fixed recall and fresh case
allocation. Only the warm arm imports the strategies. The cold arm uses the
standard choices and the same scenario exclusions. Alternate arm order by block.

Use the same 12 rounds and Drift sizes as the primary experiment. Each destination
has 24 ordinary calls, no probes and a ceiling of 2,864 trials through validation.
Record source cost separately, charge failures, and abort on incomplete runs or
an allocation mismatch. Compare paired validation pass rates using the main
experiment's block bootstrap and five percentage point threshold. Require a
strictly positive lower bound and no increase in lost baseline passes. Report
changed presets, promotions, cases gained and lost, calls, elapsed seconds and
simulator trials. Include the cost of producing a preset when interpreting reuse.

This analysis cannot affect the primary experiment's choice. Do not open any
additional test sets. The single primary Drift test uses a disjoint seed range
whose scenario groups cannot occur in this experiment.
