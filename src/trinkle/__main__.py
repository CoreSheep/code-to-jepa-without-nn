"""Run from the repository root with python -m trinkle."""

import argparse
import json
import sys
import uuid
from importlib import import_module
from pathlib import Path

from . import AgentTeam, InvalidPolicy, MemoryConfig, TeamMember, optimize, run_test
from .agents import CUSTOM, HARNESSES, PROVIDERS, api_agent, cli_agent
from .batch import MAX_WORKERS, evaluate_batch
from .sdk import DEFAULT_RETRIES, SDKS, sdk_agent
from .tasks import BUILTINS, load, title


def parser():
    cli = argparse.ArgumentParser(
        prog="trinkle" if Path(sys.argv[0]).name == "trinkle" else "python -m trinkle",
        description="Evaluate or improve a heuristic policy.",
    )
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="List built-in tasks without loading simulators.")

    def add_workers(command):
        command.add_argument(
            "--workers",
            type=int,
            default=1,
            help=f"Local processes for independent rule evaluations (1–{MAX_WORKERS}, default 1)",
        )

    test = commands.add_parser("test", help="Test a frozen run once without an agent.")
    add_workers(test)
    test.add_argument(
        "task", help="Same built-in name or trusted module:task used for optimization"
    )
    test.add_argument(
        "--run",
        required=True,
        type=Path,
        help="Directory produced by optimize --defer-test",
    )
    test.add_argument(
        "--resume",
        action="store_true",
        help="Finish an interrupted test using its original draw.",
    )
    for name, description in (
        ("init", "Print a task's baseline policy."),
        ("eval", "Score a policy on explicit cases without an agent."),
        ("optimize", "Propose, compare, freeze and audit a policy."),
    ):
        cmd = commands.add_parser(name, help=description)
        cmd.add_argument("task", help="Built-in name or trusted module:task")
        cmd.add_argument(
            "--out", type=Path, help="New file, or new directory for optimize"
        )
        if name != "eval":
            cmd.add_argument(
                "--python",
                action="store_true",
                help="Full Python policy (requires Docker to run)",
            )
        if name != "init":
            cmd.add_argument(
                "--policy", type=Path, help="Rule JSON or complete .py policy"
            )
        if name == "eval":
            cmd.add_argument(
                "--seeds", default="40100", help="Comma-separated integer case IDs"
            )
        if name in ("eval", "optimize"):
            add_workers(cmd)
        if name == "optimize":
            choices = ", ".join((*PROVIDERS, *SDKS, *CUSTOM, *HARNESSES))
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument(
                "--agent", help=choices + ", or trusted module:callable"
            )
            source.add_argument(
                "--team",
                type=Path,
                help="Trusted JSON team with named agents and optional peer challenges",
            )
            cmd.add_argument("--model")
            cmd.add_argument(
                "--base-url", help="For chat or responses, using TRINKLE_API_KEY"
            )
            cmd.add_argument(
                "--max-tokens",
                type=int,
                default=2048,
                help="Requested output token limit for API and SDK calls",
            )
            cmd.add_argument(
                "--timeout", type=float, default=120, help="Seconds per agent attempt"
            )
            cmd.add_argument(
                "--retries",
                type=int,
                help=f"Extra attempts on transient errors for openai-sdk or claude-sdk only (0–5, default {DEFAULT_RETRIES})",
            )
            cmd.add_argument(
                "--seed",
                type=int,
                help="Reproduce training and validation cases only",
            )
            train = cmd.add_mutually_exclusive_group()
            train.add_argument(
                "--train-size",
                type=int,
                help="Training cases for policy feedback (default 4)",
            )
            train.add_argument(
                "--trials",
                type=int,
                help="Legacy size for training and validation batches",
            )
            cmd.add_argument(
                "--validation-size",
                type=int,
                help="Cases per confirmation round and for final validation (default 4 or --trials)",
            )
            cmd.add_argument("--rounds", type=int, default=3)
            test_size = cmd.add_mutually_exclusive_group()
            test_size.add_argument(
                "--test-size",
                type=int,
                help="Paired test cases after freezing (default 8)",
            )
            test_size.add_argument(
                "--audit",
                dest="test_size",
                type=int,
                help="Legacy name for --test-size",
            )
            cmd.add_argument(
                "--defer-test",
                action="store_true",
                help="Stop after validation. Run 'test' only on the chosen run.",
            )
            cmd.add_argument(
                "--export-preset",
                action="store_true",
                help="Freeze team strategies for transfer. Requires --defer-test and permanently disables testing this source.",
            )
            cmd.add_argument("--preset", type=Path, help="Reviewed source preset.json")
            cmd.add_argument(
                "--preset-sha256", help="Expected SHA-256 of the reviewed preset"
            )
            cmd.add_argument(
                "--cold-start",
                action="store_true",
                help="Apply the preset's scenario exclusions without importing strategies",
            )
    return cli


def _agent(name, model, *, timeout, max_tokens, retries=None, base_url=None):
    if not 0 < timeout <= 1800:
        raise ValueError("Invalid timeout")
    if base_url and name not in CUSTOM:
        raise ValueError("Use chat or responses for custom endpoints")
    if retries is not None and name not in SDKS:
        raise ValueError("--retries requires openai-sdk or claude-sdk")
    if name in HARNESSES:
        return cli_agent(name, model, timeout=timeout)
    if name in SDKS:
        return sdk_agent(
            name,
            model,
            timeout=timeout,
            max_tokens=max_tokens,
            retries=DEFAULT_RETRIES if retries is None else retries,
        )
    if ":" in name:
        module, attr = name.split(":", 1)
        return getattr(import_module(module), attr)
    return api_agent(
        name,
        model,
        base_url=base_url,
        timeout=timeout,
        max_tokens=max_tokens,
    )


def agent_for(args):
    if not getattr(args, "team", None):
        return _agent(
            args.agent,
            args.model,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            retries=args.retries,
            base_url=args.base_url,
        )
    if any(v is not None for v in (args.model, args.retries, args.base_url)):
        raise ValueError("Set model, retries and base_url per member in the team file")
    data = json.loads(args.team.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.keys() - {
        "members",
        "challenge",
        "parallelism",
        "memory",
    }:
        raise ValueError(
            "Expected a team with members and optional challenge, parallelism and memory"
        )
    members = data.pop("members", None)
    if not isinstance(members, list) or not 2 <= len(members) <= 32:
        raise ValueError("Provide 2 to 32 team members")
    if "memory" in data:
        settings = data["memory"]
        if not isinstance(settings, dict) or settings.keys() - {"mode", "probe_calls"}:
            raise ValueError("Expected memory with mode and optional probe_calls")
        data["memory"] = MemoryConfig(**settings)
    return AgentTeam([_member(item, args) for item in members], **data)


def _member(item, args):
    fields = {
        "name",
        "agent",
        "model",
        "focus",
        "timeout",
        "max_tokens",
        "retries",
        "base_url",
        "revision",
        "stateless",
    }
    if (
        not isinstance(item, dict)
        or item.keys() - fields
        or not {"name", "agent"} <= item.keys()
    ):
        raise ValueError(
            "Invalid team member fields. Provide name and agent, never credentials"
        )
    for field in ("name", "agent", "model", "base_url"):
        if field in item and (
            not isinstance(item[field], str) or not item[field].strip()
        ):
            raise ValueError(f"Invalid member {field}")
    timeout = item.get("timeout", args.timeout)
    limit = item.get("max_tokens", args.max_tokens)
    if (
        type(timeout) not in (int, float)
        or type(limit) is not int
        or not 1 <= limit <= 16384
    ):
        raise ValueError("Invalid member timeout or max_tokens")
    agent = _agent(
        item["agent"],
        item.get("model"),
        timeout=timeout,
        max_tokens=limit,
        retries=item.get("retries"),
        base_url=item.get("base_url"),
    )
    return TeamMember(
        item["name"],
        agent,
        item.get("focus", ""),
        stateless=item.get("stateless", False),
        revision=item.get("revision"),
    )


def main():
    cli = parser()
    args = cli.parse_args()
    # Resolve explicitly requested local modules in the installed CLI, too.
    needs_import = getattr(args, "team", None) or any(
        ":" in (getattr(args, name, None) or "") for name in ("task", "agent")
    )
    if needs_import and str(Path.cwd()) not in sys.path:
        sys.path.append(str(Path.cwd()))
    if args.action == "list":
        for name, item in BUILTINS.items():
            number, label = title(name)
            group = "demo" if item.featured else "extra"
            print(f"{number}  {name:10}  {label:36}  {group}")
        return
    try:
        policy = None
        if getattr(args, "policy", None):
            if args.policy.suffix not in (".py", ".json"):
                raise ValueError("Expected a .py or .json policy file")
            source = args.policy.read_text(encoding="utf-8")
            policy = source if args.policy.suffix == ".py" else json.loads(source)
            if args.policy.suffix != ".py" and not isinstance(policy, dict):
                raise ValueError("Use an object of expressions in JSON")
        if args.action == "optimize":
            agent = agent_for(args)
            out = args.out or Path("output/trinkle") / uuid.uuid4().hex[:12]
            print(f"Experiment: {out}", file=sys.stderr)
            result = optimize(
                args.task,
                agent,
                workers=args.workers,
                out=out,
                rounds=args.rounds,
                trials=args.trials,
                train_size=args.train_size,
                validation_size=args.validation_size,
                test_size=args.test_size,
                defer_test=args.defer_test,
                seed=args.seed,
                initial=policy,
                python=args.python or isinstance(policy, str),
                preset=args.preset,
                preset_sha256=args.preset_sha256,
                export_preset=args.export_preset,
                cold_start=args.cold_start,
            )
        elif args.action == "test":
            result = run_test(
                args.task, out=args.run, workers=args.workers, resume=args.resume
            )
        elif args.action == "eval":
            result = evaluate_batch(
                args.task, map(int, args.seeds.split(",")), policy, workers=args.workers
            ).data()
        else:
            result = load(args.task).baseline(args.python)
        text = (
            result
            if isinstance(result, str)
            else json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        if args.action in ("init", "eval") and args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(text)
        else:
            sys.stdout.write(text)
    except (
        InvalidPolicy,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
        OSError,
        AttributeError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
