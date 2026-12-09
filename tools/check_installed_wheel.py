"""Install the FedCAID wheel and test it from a directory outside the source checkout."""

import argparse
import json
import os
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

TOOLS = Path(__file__).resolve().parent
CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--wheel", type=Path)
    group.add_argument("--wheel-dir", type=Path)
    parser.add_argument("--receipt", type=Path, default=Path("installed_wheel_check.json"))
    parser.add_argument("--resolve-dependencies", action="store_true")
    parser.add_argument("--cpu-torch", action="store_true")
    args = parser.parse_args()
    wheels = [args.wheel] if args.wheel else list(args.wheel_dir.glob("fedcaid-*.whl"))
    if len(wheels) != 1 or not wheels[0].is_file():
        parser.error("Select exactly one built FedCAID wheel")
    if args.cpu_torch and not args.resolve_dependencies:
        parser.error("--cpu-torch requires --resolve-dependencies")
    args.wheel = wheels[0].resolve()
    return args


def run(python, arguments, cwd, capture=False):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return subprocess.run([str(python), "-I", "-X", "utf8", *arguments], cwd=cwd, env=env,
                          stdout=subprocess.PIPE if capture else None, check=True, encoding="utf-8")


def verify(args, directory, receipt):
    environment = directory / "environment"
    shared = [] if args.resolve_dependencies else ["--system-site-packages"]
    run(sys.executable, ["-m", "venv", *shared, str(environment)], directory)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if args.cpu_torch:
        run(python, ["-m", "pip", "install", "torch==2.5.1", "--index-url", CPU_TORCH_INDEX], directory)
    flags = [] if args.resolve_dependencies else ["--no-deps", "--ignore-installed"]
    run(python, ["-m", "pip", "install", *flags, str(args.wheel)], directory)
    if args.resolve_dependencies:
        run(python, ["-m", "pip", "check"], directory)
    receipt["dependency_resolution_tested"] = args.resolve_dependencies

    checked = run(python, [str(TOOLS / "inspect_distribution.py")], directory, capture=True)
    receipt["imports_and_resources"] = json.loads(checked.stdout)
    run(python, ["-m", "experiments.fresh_forest.run", "--help"], directory)
    run(python, [str(TOOLS.parent / "tests" / "test_primary_workflow.py"), "-v"], directory)
    run(python, ["-m", "experiments.fresh_forest.demo", "--out", "demo"], directory)
    run(python, ["-m", "experiments.inference.verify_measurements"], directory)
    receipt["published_inference_measurements"] = True
    receipt["primary_cli_help"] = receipt["primary_workflow_tests"] = receipt["demo"] = True


def main():
    args = parse_args()
    with args.wheel.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    receipt = {"wheel": args.wheel.name, "wheel_sha256": digest, "outside_checkout": True, "complete": False}
    try:
        with TemporaryDirectory(prefix="fedcaid_install_") as directory:
            verify(args, Path(directory), receipt)
        receipt["complete"] = True
    finally:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Wheel verified: {args.receipt.resolve()}")


if __name__ == "__main__":
    main()
