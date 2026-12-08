"""Locate the project datasets from a checkout or an installed wheel."""

from pathlib import Path

def project_root(module_file):
    """Use the checkout root, archive directory or installed command working directory."""
    directory = Path(module_file).resolve().parent
    if directory.name == 'src' and (directory.parent / 'main.py').is_file():
        return directory.parent
    package_container = directory.parent if directory.name == 'src' else directory
    if package_container.name in {'site-packages', 'dist-packages'}:
        return Path.cwd().resolve()
    return directory
