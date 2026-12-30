# Design a playable tutorial level

[Bridge placement](../examples/level_design.py) uses Trinkle to design a level in a single move. A seed generates the start, exit and landing ranges on two cliffs. The policy sees those six numbers and places one bridge. Identical layouts share a `case_group` even if their seeds differ.

The scorer runs breadth-first search on the finished tiles. A player can walk one tile up, down, left or right. A level passes if the player can reach the exit. Shorter paths earn higher scores (negative step count). A disconnected level scores −75.

## Run offline

From the repository root with Python 3.12, use a new output directory for each experiment.

```sh
export PYTHONPATH="$PWD/src"  # Skip if Trinkle is installed
python3 -m trinkle optimize examples.level_design:task \
  --agent examples.level_design:coach --rounds 2 --seed 19 \
  --train-size 16 --validation-size 16 --test-size 32 \
  --defer-test --out output/tutorial

python3 -m trinkle test examples.level_design:task --run output/tutorial
```

The baseline puts every bridge in the center. The scripted coach checks training feedback and moves disconnected crossings into the overlap between banks. Once all training levels pass, it picks the feasible row nearest the midpoint between start and exit. The test command draws fresh layouts after selection.

## Inspect a level

```python
from examples.level_design import board, layout

print("\n".join(board(layout(1), bridge=6)))
```

Walk from `S` to `E` using open tiles (`.`) and the bridge (`=`). Walls and gaps (`#`) block movement. On this map, moving the bridge down to row 7 disconnects the crossing.
