import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from werkzeug.datastructures import MultiDict


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def load_app(path):
    spec = importlib.util.spec_from_file_location("ufo_app", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", {"ufo_app": module}):
        spec.loader.exec_module(module)
    return module


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lesson = Path(__file__).resolve().parents[2]
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        solution = cls.root / "solution"
        for relative in (
            "data/ufos.csv",
            "solution/notebook.ipynb",
            "solution/web-app/app.py",
            "solution/web-app/templates/index.html",
        ):
            target = cls.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lesson / relative, target)
        notebook = json.loads((solution / "notebook.ipynb").read_text(encoding="utf-8"))
        namespace = {}
        # Execute the actual lesson cells, never the checked-in pickle.
        with working_directory(solution), contextlib.redirect_stdout(io.StringIO()):
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    exec(
                        compile("".join(cell["source"]), f"notebook-cell-{index}", "exec"),
                        namespace,
                    )
        cls.app_path = solution / "web-app" / "app.py"
        with working_directory(cls.app_path.parent):
            cls.module = load_app(cls.app_path)
        cls.module.app.config["TESTING"] = True

    def setUp(self):
        self.client = self.module.app.test_client()
        self.values = {"seconds": "50.5", "latitude": "44.25", "longitude": "-12.75"}

    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_prediction_uses_training_feature_order_and_decimals(self):
        features = pd.DataFrame(
            [[50.5, 44.25, -12.75]], columns=["Seconds", "Latitude", "Longitude"]
        )
        countries = ["Australia", "Canada", "Germany", "UK", "US"]
        expected = countries[self.module.model.predict(features)[0]]
        with patch.object(
            self.module.model, "predict", wraps=self.module.model.predict
        ) as predict:
            response = self.client.post("/predict", data=self.values)
        self.assertEqual(response.status_code, 200)
        self.assertIn(f"Likely country: {expected}", response.get_data(as_text=True))
        pd.testing.assert_frame_equal(predict.call_args.args[0], features)

    def test_reordered_fields(self):
        original = self.client.post("/predict", data=self.values)
        reordered = self.client.post(
            "/predict", data=dict(reversed(list(self.values.items())))
        )
        self.assertEqual(reordered.status_code, 200)
        self.assertEqual(reordered.data, original.data)

    def assert_invalid(self, values):
        with patch.object(self.module.model, "predict") as predict:
            response = self.client.post("/predict", data=values)
        self.assertEqual(response.status_code, 400)
        self.assertIn("Invalid input:", response.get_data(as_text=True))
        predict.assert_not_called()

    def test_missing_extra_and_duplicate_fields(self):
        for field in self.values:
            with self.subTest(missing=field):
                self.assert_invalid(
                    {key: value for key, value in self.values.items() if key != field}
                )
        self.assert_invalid({**self.values, "country": "UK"})
        self.assert_invalid(MultiDict([*self.values.items(), ("seconds", "20")]))
        self.assert_invalid({})

    def test_non_numeric_and_non_finite_fields(self):
        for field in self.values:
            for value in ("", "abc", "NaN", "inf", "-inf", "1e309"):
                with self.subTest(field=field, value=value):
                    self.assert_invalid({**self.values, field: value})

    def test_out_of_range_fields(self):
        for field, values in (
            ("seconds", ("0", "0.99", "60.01")),
            ("latitude", ("-90.01", "90.01")),
            ("longitude", ("-180.01", "180.01")),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.assert_invalid({**self.values, field: value})

    def test_inclusive_boundaries(self):
        for seconds, latitude, longitude in ((1, -90, -180), (60, 90, 180)):
            with self.subTest(seconds=seconds):
                response = self.client.post(
                    "/predict",
                    data={"seconds": seconds, "latitude": latitude, "longitude": longitude},
                )
                self.assertEqual(response.status_code, 200)

    def test_model_path_does_not_depend_on_working_directory(self):
        with working_directory(self.root):
            module = load_app(self.app_path)
        response = module.app.test_client().post("/predict", data=self.values)
        self.assertEqual(response.status_code, 200)

    def test_missing_model_explains_setup(self):
        with tempfile.TemporaryDirectory() as temporary:
            app_path = Path(temporary) / "web-app" / "app.py"
            app_path.parent.mkdir()
            shutil.copyfile(self.app_path, app_path)
            with self.assertRaisesRegex(FileNotFoundError, "Run notebook.ipynb"):
                load_app(app_path)

    def test_direct_start_does_not_enable_debug(self):
        with working_directory(self.app_path.parent), patch("flask.Flask.run") as run:
            namespace = runpy.run_path(str(self.app_path), run_name="__main__")
        run.assert_called_once()
        self.assertFalse(run.call_args.kwargs.get("debug", False))
        self.assertFalse(namespace["app"].debug)


if __name__ == "__main__":
    unittest.main()
