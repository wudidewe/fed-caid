"""Reproduce the grouped CPU inference measurements and Figure 5."""
from pathlib import Path
import subprocess
import sys

from .verify_measurements import verify


PUBLISHED_RESULTS = Path(__file__).parent / 'results'


def verify_and_plot(results, figures):
    from .plot_inference import draw

    verify(results)
    draw(results / 'summary.csv', figures)
    print(f'Figure 5: {figures}', flush=True)


def measure(run, root, data_project, figures):
    from .check_inputs import check_inputs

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
    verify_and_plot(results, figures)
