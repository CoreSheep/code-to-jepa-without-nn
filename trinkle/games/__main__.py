"""Run all three local games with a fixed rule library."""

import argparse

from .experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="New experiment directory")
    parser.add_argument(
        "--previous",
        help="Compare against a previous game run and exclude all of its cases",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--seed", type=int, default=20261230, help="Training and validation only"
    )
    parser.add_argument("--train-size", type=int, default=64)
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--test-size", type=int, default=100)
    try:
        games = run(**vars(parser.parse_args()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for name, result in games.items():
        pair = result["test"]
        baseline, selected = pair["baseline"], pair["selected"]
        print(
            f"{name} ({result['winner']})  test passes {baseline['passes']} -> "
            f"{selected['passes']} of {selected['total']}  mean score "
            f"{baseline['mean']:.2f} -> {selected['mean']:.2f}"
        )


if __name__ == "__main__":
    main()
