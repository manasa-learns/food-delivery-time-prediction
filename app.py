import os

import joblib
from flask import Flask, jsonify, render_template, request

import model


def create_app(model_path=model.MODEL_PATH):
    app = Flask(__name__)
    if not os.path.exists(model_path):
        print("No model found, training one now (first run only)...")
        model.train(model_path)
    bundle = joblib.load(model_path)

    @app.route("/", methods=["GET", "POST"])
    def index():
        values = {k: v[4] for k, v in model.NUMERIC.items()}
        values.update({k: v[2] for k, v in model.CATEGORICAL.items()})
        errors, result = {}, None
        if request.method == "POST":
            values = request.form.to_dict()
            record, errors = model.validate(values)
            if record:
                result = model.predict(bundle, record)
        page = render_template("index.html", numeric=model.NUMERIC,
                               categorical=model.CATEGORICAL, values=values,
                               errors=errors, result=result, metrics=bundle["metrics"])
        return page, 400 if errors else 200

    @app.post("/predict")
    def predict():
        record, errors = model.validate(request.get_json(silent=True))
        if errors:
            return jsonify(errors=errors), 400
        return jsonify(model.predict(bundle, record))

    return app


if __name__ == "__main__":
    create_app().run(port=int(os.getenv("PORT", 5000)))
