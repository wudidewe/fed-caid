"""Run the FedCAID intrusion detection benchmark and its inference measurements."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ['fresh-forest']:
        arguments = arguments[1:]
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo', '--smoke', action='store_true',
                      help='Run a small CPU example without downloading datasets')
    mode.add_argument('--all-experiments', action='store_true',
                      help='Train all 21 cases, run CPU inference measurements and draw the result figures')
    mode.add_argument('--inference-from', type=Path, metavar='RUN',
                      help='Measure CPU inference using the grouped seed 42 cases in a completed run')
    mode.add_argument('--verify-inference', action='store_true',
                      help='Recompute the published inference table from call records and draw Figure 5')
    parser.add_argument('--data-project', type=Path,
                        help='Directory containing dataset/ for --inference-from (default: this checkout)')
    parser.add_argument('--out', type=Path, help='New output directory')
    parser.add_argument('--device', choices=('cpu', 'cuda'), help='Device for the full benchmark')
    args = parser.parse_args(arguments)
    if args.data_project and not args.inference_from:
        parser.error('--data-project is used with --inference-from')
    if (args.inference_from or args.verify_inference) and args.device:
        parser.error('Inference measurements use one CPU thread. Omit --device.')
    try:
        if args.verify_inference or args.inference_from:
            from experiments.inference import workflow
            if args.verify_inference:
                workflow.verify_and_plot(workflow.PUBLISHED_RESULTS,
                                         args.out or PROJECT / 'outputs' / 'published_inference_figure')
            else:
                root = (args.out or args.inference_from / 'inference').resolve()
                workflow.measure(args.inference_from.resolve(), root, (args.data_project or PROJECT).resolve(),
                                 root / 'figures')
            return 0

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
        if args.all_experiments:
            from experiments.fresh_forest.publication_figures import generate_publication_figures
            from experiments.inference.workflow import measure
            target = (args.out or PROJECT / 'outputs' / 'all_experiments' /
                      datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
            run.main([*options, '--out', str(target)])
            generate_publication_figures(target, target / 'figures')
            measure(target, target / 'inference', PROJECT, target / 'figures')
            return 0

        if args.out:
            options.extend(['--out', str(args.out)])
        return run.main(options) or 0
    except ImportError as exc:
        print(f'{exc}\nInstall dependencies with "{sys.executable}" -m pip install -r "{PROJECT / "requirements.txt"}"',
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
