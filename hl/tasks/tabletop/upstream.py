"""Load the pinned, unmodified simulator's flat imports only for tabletop tasks."""

import sys
from importlib import import_module
from pathlib import Path

SCENES = Path(__file__).resolve().parents[3] / "sim"
if not (SCENES / "evaluate.py").is_file():
    raise RuntimeError("Missing tabletop scenes. Run ./setup.sh from the checkout.")

# The upstream scorer imports env and policy by bare name. Never silently reuse
# an unrelated module from a host application or keep sim/ on its search path.
for name in ("env", "policy", "evaluate"):
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) != str(
        SCENES / f"{name}.py"
    ):
        raise ImportError(
            f"Module {name!r} conflicts with the pinned tabletop simulator"
        )

sys.path.insert(0, str(SCENES))
try:
    policy = import_module("policy")
    env = import_module("env")
    evaluate = import_module("evaluate").evaluate
finally:
    sys.path.remove(str(SCENES))

Scene = env.Scene
MOVED = env.MOVED
