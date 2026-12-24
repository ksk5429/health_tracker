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
