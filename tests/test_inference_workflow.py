"""Check the reported CPU timings and the full run command without provider files."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main
from experiments.inference import verify_measurements


class InferenceWorkflowTests(unittest.TestCase):
    def test_call_records_reproduce_all_four_published_rows(self):
        path = Path(verify_measurements.__file__).parent / "results"
        with redirect_stdout(StringIO()) as log:
            verify_measurements.verify(path)
        self.assertEqual(log.getvalue().count("4626 timings and 36 reference comparisons"), 4)

    def test_full_command_uses_the_new_training_output_for_figures_and_measurements(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp, "full").resolve()
            with patch("src.dataset_preparation.raw_source_paths", return_value=[]), \
                 patch("experiments.fresh_forest.run.main") as train, \
                 patch("experiments.fresh_forest.publication_figures.generate_publication_figures") as figures, \
                 patch("experiments.inference.workflow.measure") as measure:
                result = main.main(["--all-experiments", "--out", str(run), "--device", "cpu"])
            self.assertEqual(result, 0)
            train.assert_called_once_with(["--device", "cpu", "--out", str(run)])
            figures.assert_called_once_with(run, run / "figures")
            measure.assert_called_once_with(run, run / "inference", main.PROJECT, run / "figures")
