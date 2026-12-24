"""Reproduce the grouped CPU inference measurements and Figure 5."""
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

from .verify_measurements import verify


PUBLISHED_RESULTS = Path(__file__).parent / 'results'


def check_recordings(output=None):
    """The archived measurements are for numerical verification only."""
    verify(PUBLISHED_RESULTS)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        copyfile(PUBLISHED_RESULTS / 'summary.csv', output / 'verified_recordings.csv')


def measure(run, root, data_project, figures):
    from .check_inputs import check_inputs
    from .plot_inference import draw

    root.mkdir(parents=True, exist_ok=False)
    inputs, results = root / 'inputs', root / 'results'
    # Recover the original receiver rows, then free the full source tables before timing.
    subprocess.run([sys.executable, '-m', 'experiments.inference.prepare_inputs',
                    '--project', str(data_project), '--run', str(run), '--out', str(inputs)],
                   check=True, cwd=Path(__file__).resolve().parents[2])
    check_inputs(inputs)
    # A fresh process sets numerical thread limits before importing PyTorch.
    subprocess.run([sys.executable, '-m', 'experiments.inference.measure_inference',
                    '--run', str(run), '--inputs', str(inputs), '--out', str(results)],
                   check=True, cwd=Path(__file__).resolve().parents[2])
    rows = verify(results)
    figures.mkdir(parents=True, exist_ok=True)
    copyfile(results / 'summary.csv', figures / 'table_s14_inference.csv')
    draw(rows, figures)
    print(f'Figure 5: {figures}', flush=True)
