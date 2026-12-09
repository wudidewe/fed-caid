"""Run the archived compact adapter, reserved TEST and score margin experiments."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = 'https://github.com/wudidewe/fed-caid.git'
MARGIN_SOURCE = ROOT / 'tools/archives/score_margins_108f487.zip'
MARGIN_DIGEST = '734f9df525741afda8ff3d4511806dc64ff0131a4ea58554cf94dd4bd0dec02a'
ZENODO = {
    'development': ('24857754', 'fed-caid-v1.0.0.zip',
                    '97145d59fea1c04ec0d8ca785c523b6db9560191854674b7cd167cf3d3b84ecc'),
    'reserved-test': ('24857830', 'fed-caid-review-20261205.zip',
                      'dd642c3907b7855eb9910cab15fbb58b7b024bf3127a8b213df4f1c817d58d73'),
}
COMMITS = {
    'development': '29fc027963374bb05b9d3f783ad942e59bd8323d',
    'reserved-test': '72b88e2a2d90c2ebcfffc9535be3d63402357b86',
    'score-margins': '108f487d8676505f619b4913525b692104392366',
}
MIRROR_TAGS = {
    'development': ('v1.0.0', '742fa002fb2794ef3589bbd9e83913c03332e1b7'),
    'reserved-test': ('review-20261205', '5ceba43e97ff0787d8506373a0eeae447cd38e87'),
}


def provider_files(data_dir):
    """Map the 19 original provider files to the canonical paths in the archived recipes."""
    files = {}
    recipes = ROOT / 'src/fedcaid_resources/preparation'
    for manifest in sorted(recipes.glob('*/recipe.json')):
        recipe = json.loads(manifest.read_text(encoding='utf8'))
        folder = data_dir / recipe['raw_directory']
        available = {p.name.casefold(): p for p in folder.iterdir()} if folder.is_dir() else {}
        for row in recipe['source_files']:
            relative = Path(recipe['raw_directory']) / row['filename']
            candidates = (available.get(n.casefold()) for n in [row['filename'], *row.get('aliases', [])])
            source = next((p for p in candidates if p and p.is_file() and p.stat().st_size == row['bytes']), None)
            if source is None:
                raise ValueError(f'Expected {row["bytes"]:,} bytes at {data_dir / relative}. See dataset/README.md.')
            files[relative] = source.resolve()
    return files


def unpack(archive, directory, expected_digest):
    if sha256(archive.read_bytes()).hexdigest() != expected_digest:
        raise ValueError(f'Archive does not match the published source: {archive}')
    with ZipFile(archive) as source:
        member = min((name for name in source.namelist() if Path(name).name == 'main.py'),
                     key=lambda name: len(Path(name).parts))
        source.extractall(directory)
    return (directory / member).parent


def checkout(task, directory, repository, archive_dir):
    if task == 'score-margins' and MARGIN_SOURCE.is_file():
        return unpack(MARGIN_SOURCE, directory, MARGIN_DIGEST)
    if task in ZENODO and not repository:
        record, filename, digest = ZENODO[task]
        if archive_dir:
            archive = archive_dir / filename
            if not archive.is_file() and (archive_dir / 'wudidewe' / filename).is_file():
                archive = archive_dir / 'wudidewe' / filename
        else:
            url = f'https://zenodo.org/api/records/{record}/files/wudidewe%2F{filename}/content'
            archive = directory.parent / filename
            archive.parent.mkdir(exist_ok=True, parents=True)
            with urlopen(Request(url, headers={'User-Agent': 'FedCAID'}), timeout=60) as response:
                archive.write_bytes(response.read())
        return unpack(archive, directory, digest)
    subprocess.run(['git', 'init', '--quiet', str(directory)], check=True)
    git = ['git', '-C', str(directory)]
    fetch = [*git, 'fetch', '--quiet', '--no-tags', '--depth', '1', repository or REPOSITORY]
    gitee = repository in ('https://gitee.com/liuluz/fed-caid.git', 'https://gitee.com/liuluz/fed-caid')
    mirror_tag = MIRROR_TAGS.get(task) if repository else None
    if not (gitee and mirror_tag):
        original = subprocess.run([*fetch, COMMITS[task]], capture_output=True, text=True)
        if original.returncode and not mirror_tag:
            raise ValueError(f'Unable to fetch {COMMITS[task]}: {original.stderr.strip()}')
        if original.returncode == 0:
            mirror_tag = None
    if mirror_tag:
        tag, tree = mirror_tag
        subprocess.run([*fetch, f'refs/tags/{tag}'], check=True)
        actual = subprocess.check_output([*git, 'rev-parse', 'FETCH_HEAD^{tree}'], text=True).strip()
        if actual != tree:
            raise ValueError(f'The source tree at {tag} does not match the archived benchmark.')
        print(f'Using source mirror tag {tag} for {task}.', flush=True)
    subprocess.run([*git, '-c', 'core.autocrlf=false', 'checkout', '--quiet', '--detach', 'FETCH_HEAD'], check=True)
    return directory


def stage_data(files, destination):
    """Use ordinary hard links where supported and make a local copy on other volumes."""
    linked = 0
    for name, source in files.items():
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        try:
            os.link(source, target)
            linked += 1
        except OSError:
            shutil.copyfile(source, target)
    print(f'Provider CSVs staged in {destination} ({linked} hard links and {len(files)-linked} copies).', flush=True)


def arguments(task, data, output):
    if task == 'development':
        return ['main.py', '--full-review']
    return ['main.py', task, '--data-root', str(data), '--out', str(output / task)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['all', *COMMITS], help='Archived experiment to reproduce')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'dataset',
                        help='Root containing the 19 provider CSVs listed in dataset/README.md')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/archived',
                        help='Parent directory for new, separate source and output directories')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--repository', help='Use a Git source URL or a local repository with the archived revisions or mirror tags')
    sources.add_argument('--archive-dir', type=Path, help='Directory containing both original Zenodo ZIP downloads')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='List commits and check input filenames and sizes')
    mode.add_argument('--check', action='store_true', help='Prepare the sources and CSVs, then check each command with --help')
    args = parser.parse_args()
    tasks = list(COMMITS) if args.task == 'all' else [args.task]
    files = provider_files(args.data_dir.resolve())
    print(f'{len(files)} provider CSVs located. Each archived experiment verifies its input digests.', flush=True)
    for task in tasks:
        if task == 'score-margins':
            source = MARGIN_SOURCE.name if MARGIN_SOURCE.is_file() else args.repository or REPOSITORY
        else:
            source = args.repository or args.archive_dir or f'https://doi.org/10.5281/zenodo.{ZENODO[task][0]}'
        print(f'{task}: {COMMITS[task]} ({source})', flush=True)
    if args.dry_run:
        for task in tasks:
            cmd = arguments(task, Path('DATASET_DIRECTORY'), Path('RUN_DIRECTORY'))
            print(subprocess.list2cmdline([sys.executable, *cmd]), flush=True)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    run = Path(mkdtemp(prefix='run_', dir=args.out.resolve()))
    print(f'Archived experiments: {run}', flush=True)
    repository = args.repository
    if repository and Path(repository).is_dir():
        repository = str(Path(repository).resolve())
    work = {task: checkout(task, run / 'source' / task, repository, args.archive_dir) for task in tasks}
    # The original development launcher expects its own dataset/ directory. The
    # other two commands accept --data-root and can read the same physical files.
    data = work[tasks[0]] / 'dataset'
    stage_data(files, data)
    for task in tasks:
        command = arguments(task, data, run)
        if args.check:
            command = (['main.py'] if task == 'development' else ['main.py', task]) + ['--help']
        print(f'[{task}] {subprocess.list2cmdline([sys.executable, *command])}', flush=True)
        subprocess.run([sys.executable, *command], cwd=work[task], check=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
