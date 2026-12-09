import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

model_path = Path(__file__).resolve().parent.parent / "ufo-model.pkl"
if not model_path.is_file():
    raise FileNotFoundError(
        f"Model not found at {model_path}. Run notebook.ipynb in the directory "
        "above web-app to train and save your own model before starting the app."
    )
with model_path.open("rb") as model_file:
    model = pickle.load(model_file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    fields = {"seconds": (1, 60), "latitude": (-90, 90), "longitude": (-180, 180)}
    error = (
        "Invalid input: provide exactly one numeric value for seconds (1 to 60), "
        "latitude (-90 to 90), and longitude (-180 to 180)."
    )
    if set(request.form) != set(fields) or any(
        len(request.form.getlist(field)) != 1 for field in fields
    ):
        return render_template("index.html", prediction_text=error), 400

    features = []
    for field, (minimum, maximum) in fields.items():
        try:
            value = float(request.form[field])
        except ValueError:
            return render_template("index.html", prediction_text=error), 400
        if not math.isfinite(value) or not minimum <= value <= maximum:
            return render_template("index.html", prediction_text=error), 400
        features.append(value)

    final_features = pd.DataFrame(
        [features], columns=["Seconds", "Latitude", "Longitude"]
    )
    prediction = model.predict(final_features)

    output = prediction[0]

    countries = ["Australia", "Canada", "Germany", "UK", "US"]

    return render_template(
        "index.html", prediction_text="Likely country: {}".format(countries[output])
    )


if __name__ == "__main__":
    app.run(debug=False)
