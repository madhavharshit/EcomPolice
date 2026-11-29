"""Dashboard regressions for the saved classroom experiment."""
import unittest
from pathlib import Path

import joblib
from sklearn.metrics import confusion_matrix
from streamlit.testing.v1 import AppTest

from src.returns_lab.experiment import ARTIFACT, REGIMES

APP = Path(__file__).resolve().parents[1] / "app.py"


@unittest.skipUnless(ARTIFACT.is_file(), "Build the return-request experiment before testing the classroom dashboard")
class ClassroomDashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=45).run()

    def open(self, label):
        next(button for button in self.app.sidebar.button if button.label == label).click().run()
        self.assertFalse(self.app.exception)

    def check_chart(self):
        self.assertFalse(self.app.exception)
        image = self.app.get("image")[0].proto.imgs[0]
        self.assertTrue(image.caption)
        self.assertTrue(image.url)
        return image.url

    def test_exploration_views_render_distinct_charts(self):
        self.open("Simulation data")
        charts = set()
        for population in REGIMES:
            self.app.selectbox[0].select(population).run()
            for view in self.app.radio[0].options:
                self.app.radio[0].set_value(view).run()
                charts.add(self.check_chart())
        self.assertEqual(len(charts), len(REGIMES) * 4)

    def test_worked_examples_and_design_render(self):
        self.open("Features & labels")
        for outcome in self.app.selectbox[1].options:
            self.app.selectbox[1].select(outcome).run()
            self.check_chart()
            self.assertEqual(len(self.app.dataframe[0].value), 6)
        self.app.radio[0].set_value("Model reliance").run()
        self.check_chart()
        self.open("Experiment design")
        self.check_chart()

    def test_evaluation_matches_scored_requests(self):
        bundle = joblib.load(ARTIFACT)
        threshold = bundle["entries"][bundle["winner"]]["threshold"]
        self.open("Return evaluation")
        for population in REGIMES:
            self.app.selectbox[0].select(population).run()
            rows = bundle["samples"].loc[bundle["samples"].Population.eq(population)]
            _, fp, fn, tp = confusion_matrix(rows.Truth, rows.Score.ge(threshold)).ravel()
            self.assertEqual(self.app.metric[0].value, f"{tp/(tp+fp):.1%}")
            self.assertEqual(self.app.metric[1].value, f"{tp/(tp+fn):.1%}")
            self.check_chart()
        self.app.toggle[0].set_value(True).run()
        self.app.slider[0].set_value(0.).run()
        self.assertEqual(self.app.metric[1].value, "100.0%")
        self.app.slider[0].set_value(1.).run()
        self.assertEqual(self.app.metric[1].value, "0.0%")
        for view in ["Ranking", "Calibration", "Compare models"]:
            self.app.radio[0].set_value(view).run()
            self.check_chart()
