"""Every blood chart must show one marker, with the values of the table.

Run from repo root: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import derived_metrics
import generate_charts
import generate_interactive

TABLE = pd.read_csv(derived_metrics.PROCESSED / "blood_tests.csv", parse_dates=["date"])
NUMBERS = TABLE[TABLE["is_numeric"] == True]
MARKERS = {name: [float(v) for v in group["value"]] for name, group in NUMBERS.groupby("marker")}


class BloodMarkers(unittest.TestCase):
    def check_static_chart(self, draw):
        with mock.patch.object(generate_charts, "save") as save:
            draw()
        for ax in save.call_args.args[0].axes:
            with self.subTest(panel=ax.get_title()):
                self.assertIn(list(ax.lines[0].get_ydata()), MARKERS.values())

    def test_interactive_page(self):
        traces = generate_interactive.build_blood_fig().data
        self.assertEqual(len(traces), 10)
        for trace in traces:
            with self.subTest(panel=trace.name):
                self.assertIn(list(trace.y), MARKERS.values())

    def test_biomarker_chart(self):
        self.check_static_chart(generate_charts.chart_blood_tests)

    def test_projection_chart(self):
        self.check_static_chart(generate_charts.chart_blood_trajectories)

    def panels(self):
        """Title and texts of every blood panel, of the pictures and of the interactive page."""
        for draw in (generate_charts.chart_blood_tests, generate_charts.chart_blood_trajectories):
            with mock.patch.object(generate_charts, "save") as save:
                draw()
            for ax in save.call_args.args[0].axes:
                yield ax.get_title(), [text.get_text().strip() for text in ax.texts]
        fig = generate_interactive.build_blood_fig()
        notes = [note.text for note in fig.layout.annotations]
        for trace, title in zip(fig.data, notes):
            yield title, [*trace.text, *notes[len(fig.data):]]

    def test_lines_are_named_as_in_the_nih_table(self):
        """ATP III, NIH publication 01-3305. The page of MedlinePlus gives 0.7 to 1.3 for the creatinine of men."""
        names = {"Total Chol": "desirable below 200", "LDL": "borderline high from 130", "HDL": "low below 40",
                 "Creatinine": "upper normal 1.3"}
        for title, texts in self.panels():
            for marker, name in names.items():
                if title.startswith(marker):
                    with self.subTest(panel=title):
                        self.assertIn(name, texts)

    def test_values_are_shown_as_measured_and_with_their_unit(self):
        for title, texts in self.panels():
            with self.subTest(panel=title):
                self.assertRegex(title, r"\((mg/dL|g/dL|IU/L|%)\)$")
                if title.startswith("Creatinine"):
                    self.assertIn("1.28", texts)

    def test_alert_names_the_first_day_beyond_the_limit(self):
        """The line reaches 1.3 after 548.25 of 731 days."""
        rising = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2026-01-01"]), "value": [1.0, 1.4],
                               "marker": "CREATININE (mg/dL)", "is_numeric": True})
        _, alerts = derived_metrics.compute_blood_trajectories(rising)
        self.assertEqual([day.strftime("%Y-%m-%d") for day in alerts["projected_crossing_date"]], ["2025-07-03"])

    def test_every_line_of_the_charts_can_raise_an_alert(self):
        """Values that stay beyond a limit, or cross it, are named; the limit is a line of the charts."""
        for marker, lines in derived_metrics.REFERENCE_LINES.items():
            limits = derived_metrics.CLINICAL_THRESHOLDS.get(marker, {})
            side = "upper" if "upper" in limits else "lower"
            with self.subTest(marker=marker):
                self.assertIn(limits.get(side), [value for value, _ in lines])
                beyond = limits[side] * (1.1 if side == "upper" else 0.9)
                constant = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2025-01-01", "2026-01-01"]),
                                         "value": beyond, "marker": marker, "is_numeric": True})
                _, alerts = derived_metrics.compute_blood_trajectories(constant)
                self.assertEqual(list(alerts["threshold"]), [limits[side]])

    def test_a_marker_of_one_day_gets_no_line(self):
        rows = [("2024-01-01", 1.0, "GAMMA-GT"), ("2025-01-01", 2.0, "GAMMA-GT"),
                ("2025-01-01", 5.0, "FBS"), ("2025-01-01", 6.0, "FBS")]
        table = pd.DataFrame(rows, columns=["date", "value", "marker"]).assign(is_numeric=True)
        table["date"] = pd.to_datetime(table["date"])
        projections, _ = derived_metrics.compute_blood_trajectories(table)
        self.assertEqual(set(projections["marker"]), {"GAMMA-GT"})

    def test_a_marker_keeps_its_history_under_a_new_name(self):
        """The report of April 2026 writes uric acid and vitamin D in Korean."""
        projections, _ = derived_metrics.compute_blood_trajectories(TABLE)
        for name in ("URIC ACID(mg/dL)", "VITAMIN D (ng/mL)"):
            with self.subTest(marker=name):
                r_squared = projections[projections["marker"] == name]["r_squared"].iloc[0]
                self.assertLess(r_squared, 0.9999, "a line through two values always fits")

    def test_alert_names_the_last_measured_value(self):
        _, alerts = derived_metrics.compute_blood_trajectories(TABLE)
        self.assertGreater(len(alerts), 0)
        for alert in alerts.itertuples():
            self.assertEqual(alert.current_value, MARKERS[alert.marker][-1])

    def test_ratio_is_not_judged_as_creatinine(self):
        ratio = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2026-01-01"]), "value": [12, 14],
                              "marker": "BUN/Creatinine Ratio", "is_numeric": True})
        _, alerts = derived_metrics.compute_blood_trajectories(ratio)
        self.assertEqual(len(alerts), 0)


if __name__ == "__main__":
    unittest.main()
