"""Check the installed distribution, its data preparation recipes and vendor notices."""

import json
import sys
from importlib import import_module, resources
from importlib.metadata import distribution
from pathlib import Path

from src._iov_layout import project_root
from src.dataset_preparation import raw_source_paths

DATASETS = ("CIC-IoV-2024", "Car-Hacking", "CIC-IDS-2017", "CIC-UNSW-NB15")
RECIPE_FILES = ("recipe.json", "heldout_identities.csv", "excluded_identities.csv")


def inspect_installation():
    package = distribution("fedcaid")
    prefix = Path(sys.prefix).resolve()
    modules = []
    for file in package.files:
        if file.suffix != ".py" or file.parts[0] not in {"experiments", "src"}:
            continue
        parts = file.parts[:-1] if file.name == "__init__.py" else (*file.parts[:-1], file.stem)
        name = ".".join(parts)
        origin = Path(import_module(name).__file__).resolve()
        if not origin.is_relative_to(prefix):
            raise RuntimeError(f"{name} resolved outside the installed environment: {origin}")
        modules.append(name)

    layout = import_module("src._iov_layout")
    if project_root(layout.__file__) != Path.cwd().resolve():
        raise RuntimeError("The installed runner did not use the working directory as the project root")

    files = resources.files("src.fedcaid_resources").joinpath("preparation")
    dataset_root = Path.cwd() / "dataset"
    sources = []
    for dataset in DATASETS:
        sources.extend(raw_source_paths(dataset, dataset_root))
        for name in RECIPE_FILES:
            if not files.joinpath(dataset, name).is_file():
                raise FileNotFoundError(f"Missing preparation resource: {dataset}/{name}")
    if len(sources) != 19 or any(not path.is_relative_to(dataset_root) for path in sources):
        raise ValueError("Bundled recipes did not locate the 19 sources under the working directory")
    vendor = resources.files("src.vendor")
    for filename in ("RTDL_LICENSE.txt", "TABM_LICENSE.txt", "NOTICE.md"):
        if not vendor.joinpath(filename).is_file():
            raise FileNotFoundError(f"Missing vendor notice: {filename}")

    return {"distribution": package.metadata["Name"], "version": package.version,
            "modules": sorted(modules), "dataset_sources": len(sources), "preparation_files": len(DATASETS) * len(RECIPE_FILES)}


if __name__ == "__main__":
    print(json.dumps(inspect_installation()))
