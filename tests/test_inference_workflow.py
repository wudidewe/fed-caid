"""Check the reported CPU timings and the full run command without provider files."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image

import main
from experiments.fresh_forest import publication_figures
from experiments.fresh_forest import run as benchmark
from experiments.inference import verify_measurements, workflow


class InferenceWorkflowTests(unittest.TestCase):
    def test_call_records_reproduce_all_four_published_rows(self):
        path = Path(verify_measurements.__file__).parent / "results"
        with redirect_stdout(StringIO()) as log:
            verify_measurements.verify(path)
        self.assertEqual(log.getvalue().count("4626 timings and 36 reference comparisons"), 4)

    def test_all_primary_commands_use_the_same_workflow(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp, "full").resolve()
            for args in ([], ["fresh-forest"], ["--all-experiments"]):
                with self.subTest(args=args), patch("src.dataset_preparation.raw_source_paths", return_value=[]), \
                     patch.object(benchmark, "main", return_value=0) as train:
                    result = main.main([*args, "--out", str(run), "--device", "cpu"])
                    self.assertEqual(result, 0)
                    train.assert_called_once_with(["--device", "cpu", "--out", str(run)])

    def test_case_results_feed_both_the_plots_and_the_timings(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            with patch("experiments.fresh_forest.report.summarize"), \
                 patch("experiments.fresh_forest.outcomes.summarize_outcomes"), \
                 patch("experiments.fresh_forest.publication_figures.generate_publication_figures") as figures, \
                 patch("experiments.inference.workflow.measure") as measure, redirect_stdout(StringIO()):
                benchmark.finish_run(run, main.PROJECT, 21)
            figures.assert_called_once_with(run, run / "figures")
            measure.assert_called_once_with(run, run / "inference", main.PROJECT, run / "figures")
            self.assertEqual(json.loads((run / "progress.json").read_text())["status"], "complete")

    def test_failed_timing_does_not_mark_the_run_as_finished(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            with patch("experiments.fresh_forest.report.summarize"), \
                 patch("experiments.fresh_forest.outcomes.summarize_outcomes"), \
                 patch("experiments.fresh_forest.publication_figures.generate_publication_figures"), \
                 patch("experiments.inference.workflow.measure", side_effect=ValueError("bad timing")), \
                 redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "bad timing"):
                benchmark.finish_run(run, main.PROJECT, 21)
            record = json.loads((run / "progress.json").read_text())
            self.assertEqual((record["status"], record["stage"], record["completed"]),
                             ("failed", "inference_and_figure_5", 21))

    def test_recorded_call_check_is_numeric_only(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            output = Path(tmp) / "records"
            with patch("experiments.inference.plot_inference.draw") as draw:
                result = main.main(["--verify-inference", "--out", str(output)])
            self.assertEqual(result, 0)
            self.assertEqual([p.name for p in output.iterdir()], ["verified_recordings.csv"])
            draw.assert_not_called()

    def test_timing_figure_uses_the_measurements_written_by_its_own_run(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = Path(tmp)
            timing = run / "inference"
            figures = run / "figures"
            rows = [{"dataset": "synthetic", "serial_median_ms": 0.42}]

            def measure_step(command, **kwargs):
                if "experiments.inference.measure_inference" in command:
                    results = Path(command[command.index("--out") + 1])
                    results.mkdir()
                    pd.DataFrame(rows).to_csv(results / "summary.csv", index=False)

            with patch("experiments.inference.check_inputs.check_inputs"), \
                 patch.object(workflow.subprocess, "run", side_effect=measure_step), \
                 patch.object(workflow, "verify", return_value=rows) as verify, \
                 patch("experiments.inference.plot_inference.draw") as draw:
                workflow.measure(run, timing, main.PROJECT, figures)
            verify.assert_called_once_with(timing / "results")
            draw.assert_called_once_with(rows, figures)
            self.assertEqual(pd.read_csv(figures / "table_s14_inference.csv").to_dict("records"), rows)

    def test_benchmark_plot_uses_the_saved_seed_averages(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            samples = pd.DataFrame(dict(dataset=["synthetic"] * 2, mode=["shared_forest"] * 2,
                                        seed=[42, 43], macro_f1=[.25, .75],
                                        observed_classes=[2, 2], defined_classes=[3, 3]))
            means = publication_figures._benchmark_table(samples, output)
            table = pd.read_csv(output / "benchmark_macro_f1.csv", index_col=["dataset", "mode"])
            pd.testing.assert_frame_equal(means, table)
            self.assertEqual(means.loc[("synthetic", "shared_forest"), "mean_pct"], 50)

    def test_vector_and_rgb_exports(self):
        from matplotlib import pyplot as plt
        from experiments.figure_export import save_figure

        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            figure, ax = plt.subplots(figsize=(1, .5))
            ax.set_axis_off()
            ax.plot([0, 1], [0, 1])
            save_figure(figure, output, "sample")
            with Image.open(output / "sample.png") as bitmap:
                self.assertEqual(bitmap.mode, "RGB")
                self.assertEqual(bitmap.size, (1200, 600))
                self.assertAlmostEqual(bitmap.info["dpi"][0], 1200, places=1)
            self.assertTrue((output / "sample.pdf").read_bytes().startswith(b"%PDF-"))
            self.assertIn("<svg", (output / "sample.svg").read_text(encoding="utf-8"))
