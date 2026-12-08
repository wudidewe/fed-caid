"""Train the FedCAID benchmark or run its CPU example on synthetic traffic features."""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ['fresh-forest']:
        arguments = arguments[1:]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--demo', '--smoke', action='store_true',
                        help='Run a small CPU example without downloading datasets')
    parser.add_argument('--out', type=Path, help='New output directory')
    parser.add_argument('--device', choices=('cpu', 'cuda'), help='Device for the full benchmark')
    args = parser.parse_args(arguments)
    try:
        if args.demo:
            if args.device == 'cuda':
                parser.error('The synthetic example uses CPU.')
            from experiments.fresh_forest.demo import run_demo
            run_demo(args.out)
            return 0

        from src.dataset_preparation import raw_source_paths
        from experiments.fresh_forest import run
        missing = [path for name in run.DATASETS for path in raw_source_paths(name, PROJECT / 'dataset')
                   if not path.is_file()]
        if missing:
            print('Missing dataset files (see dataset/README.md):', file=sys.stderr)
            for path in missing:
                print(f'  {path.relative_to(PROJECT)}', file=sys.stderr)
            print('Run python main.py --demo for the synthetic CPU example.', file=sys.stderr)
            return 2
        options = ['--device', args.device] if args.device else []
        if args.out:
            options.extend(['--out', str(args.out)])
        return run.main(options) or 0
    except ImportError as exc:
        print(f'{exc}\nInstall dependencies with "{sys.executable}" -m pip install -r "{PROJECT / "requirements.txt"}"',
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
