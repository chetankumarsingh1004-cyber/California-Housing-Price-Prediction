"""
main.py
--------
Flask backend for the California Housing price predictor.

Expects two files in the same folder as this script:
  - pipeline.pkl  -> a fitted sklearn Pipeline/ColumnTransformer that does
                     all preprocessing (scaling, one-hot encoding of
                     ocean_proximity, feature engineering, etc.)
  - model.pkl     -> the fitted regression model (trained on the OUTPUT
                     of the pipeline above)

If your setup is different (e.g. pipeline.pkl already includes the model
as the last step), see the NOTE inside predict() below — one line change
is all that's needed.
"""
# environment - chetanenv(3.13.11)
import os
import pickle
import traceback

import joblib
import numpy as np
import pandas as pd
import requests as http_requests
from flask import Flask, request, jsonify, render_template

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

app = Flask(__name__)

# ---------------------------------------------------------------------
# Optional AI helper (explains what to fill in each field).
# Set the ANTHROPIC_API_KEY environment variable to enable it; the app
# still works fine for predictions if it's not set.
# ---------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY) if (Anthropic and ANTHROPIC_API_KEY) else None

FIELD_HELP_SYSTEM_PROMPT = """You are a short, friendly helper embedded inside a California housing
price prediction web form. The form has exactly these fields:

- longitude (decimal degrees, negative, roughly -124.3 to -114.1 in California)
- latitude (decimal degrees, roughly 32.5 to 42.0 in California)
- housing_median_age (years, typically 1-52)
- total_rooms (TOTAL rooms across all houses in the block, not per house)
- total_bedrooms (TOTAL bedrooms across all houses in the block)
- population (total people living in the block)
- households (total occupied housing units in the block)
- median_income (in tens of thousands of USD, e.g. 8.28 means $82,800)
- ocean_proximity (one of: <1H OCEAN, INLAND, ISLAND, NEAR BAY, NEAR OCEAN)

Answer ONLY questions about what value to enter in these fields, or how the
prediction/form works. Keep answers to 2-4 short sentences, plain language,
no markdown headers. If asked something unrelated to this form, briefly say
you can only help with filling out this housing form."""

# California's approximate bounding box, used to sanity-check geolocation.
CA_LAT_RANGE = (32.4, 42.1)
CA_LON_RANGE = (-124.5, -113.9)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_PATH = os.path.join(BASE_DIR, "pipeline.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# ---------------------------------------------------------------------
# Load the pipeline and model once, at startup (not on every request)
# ---------------------------------------------------------------------
def load_artifact(path):
    """
    Load a .pkl file that was produced by either joblib.dump() or pickle.dump().

    scikit-learn objects (Pipelines, ColumnTransformers, models with numpy
    arrays inside) are usually saved with joblib, since it handles numpy
    data more efficiently -- but the resulting file doesn't always parse
    correctly with a plain pickle.load(). This tries joblib first (it can
    also open plain-pickle files), then falls back to pickle, and raises a
    clear error if a file is missing, empty, or corrupted either way.
    """
    if not os.path.exists(path):
        raise RuntimeError(f"File not found: {path}")
    if os.path.getsize(path) == 0:
        raise RuntimeError(f"File is empty (0 bytes): {path}. Re-save/re-upload it.")

    try:
        return joblib.load(path)
    except Exception as joblib_err:
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as pickle_err:
            raise RuntimeError(
                f"Could not load {os.path.basename(path)}. "
                f"Tried joblib.load() -> {joblib_err} | "
                f"Tried pickle.load() -> {pickle_err}. "
                f"This usually means the file is corrupted (e.g. transferred in "
                f"text mode instead of binary) or was saved with an incompatible "
                f"library version. Try re-saving it with "
                f"joblib.dump(obj, 'file.pkl') and re-copying the file in binary mode."
            )


pipeline = None
model = None
load_error = None

try:
    pipeline = load_artifact(PIPELINE_PATH)
    model = load_artifact(MODEL_PATH)
except Exception as e:
    # We don't crash the app on import so that / still renders and shows
    # a helpful error instead of a blank 500 page.
    load_error = str(e)
    print("ERROR loading pipeline/model:", load_error)


# The exact columns the pipeline was fitted on, in this order.
# This MUST match the columns/order used during training (before the
# target column median_house_value).
FEATURE_COLUMNS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "ocean_proximity",
]

OCEAN_PROXIMITY_CATEGORIES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


@app.route("/")
def home():
    return render_template("index.html", ocean_categories=OCEAN_PROXIMITY_CATEGORIES)


@app.route("/predict", methods=["POST"])
def predict():
    if load_error:
        return jsonify({"error": f"Model/pipeline failed to load on the server: {load_error}"}), 500

    try:
        data = request.get_json(force=True)

        # ---- 1. Pull + validate each field --------------------------------
        missing = [c for c in FEATURE_COLUMNS if c not in data or data[c] in (None, "")]
        if missing:
            return jsonify({"error": f"Missing value(s) for: {', '.join(missing)}"}), 400

        try:
            row = {
                "longitude": float(data["longitude"]),
                "latitude": float(data["latitude"]),
                "housing_median_age": float(data["housing_median_age"]),
                "total_rooms": float(data["total_rooms"]),
                "total_bedrooms": float(data["total_bedrooms"]),
                "population": float(data["population"]),
                "households": float(data["households"]),
                "median_income": float(data["median_income"]),
                "ocean_proximity": str(data["ocean_proximity"]),
            }
        except (TypeError, ValueError):
            return jsonify({"error": "All numeric fields must be valid numbers."}), 400

        if row["ocean_proximity"] not in OCEAN_PROXIMITY_CATEGORIES:
            return jsonify({
                "error": f"ocean_proximity must be one of: {', '.join(OCEAN_PROXIMITY_CATEGORIES)}"
            }), 400

        # ---- 2. Build a single-row DataFrame in the correct column order --
        input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        # ---- 3. Run it through the preprocessing pipeline, then the model -
        # NOTE: if your pipeline.pkl was saved as a full pipeline that
        # ALREADY ends with the regressor (i.e. pipeline.predict(input_df)
        # alone gives you the price), replace the two lines below with:
        #     prediction = pipeline.predict(input_df)
        transformed = pipeline.transform(input_df)
        prediction = model.predict(transformed)

        predicted_price = float(np.ravel(prediction)[0])

        return jsonify({
            "prediction": round(predicted_price, 2),
            "prediction_formatted": f"${predicted_price:,.2f}"
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/geo-lookup", methods=["POST"])
def geo_lookup():
    """
    Given a latitude/longitude (from the browser's 'use my location' button,
    which itself is usually backed by Google's location service on Chrome/
    Android), try to fill in population/households by reverse-geocoding to
    a US Census block group and pulling its population estimate.

    This is best-effort: the Census Bureau's API is free and needs no key,
    but current ACS estimates won't exactly match the model's original 1990
    census training data — treat the numbers as a starting point, not a
    guarantee of accuracy.
    """
    data = request.get_json(force=True)
    try:
        lat = float(data["latitude"])
        lon = float(data["longitude"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "latitude and longitude are required numbers."}), 400

    result = {
        "latitude": lat,
        "longitude": lon,
        "in_california": CA_LAT_RANGE[0] <= lat <= CA_LAT_RANGE[1] and CA_LON_RANGE[0] <= lon <= CA_LON_RANGE[1],
    }

    # Step 1: reverse-geocode the point to a Census block group (free, no key)
    block_group = {}
    try:
        geo_resp = http_requests.get(
            "https://geocoding.geo.census.gov/geocoder/geographies/coordinates",
            params={
                "x": lon, "y": lat,
                "benchmark": "Public_AR_Current",
                "vintage": "Current_Current",
                "format": "json",
            },
            timeout=8,
        )
        geographies = geo_resp.json()["result"]["geographies"]
        groups = geographies.get("Census Block Groups", [])
        if groups:
            bg = groups[0]
            block_group = {
                "state_fips": bg["STATE"],
                "county_fips": bg["COUNTY"],
                "tract": bg["TRACT"],
                "block_group": bg["BLKGRP"],
            }
            result["address_hint"] = f"Tract {bg['TRACT']}, {bg.get('COUNTY', '')} County area"
    except Exception:
        pass  # best-effort only; the form still works without this

    # Step 2: pull a population / housing-units estimate for that block group
    if block_group:
        try:
            acs_resp = http_requests.get(
                "https://api.census.gov/data/2022/acs/acs5",
                params={
                    "get": "B01003_001E,B25001_001E",  # total population, total housing units
                    "for": f"block group:{block_group['block_group']}",
                    "in": f"state:{block_group['state_fips']} county:{block_group['county_fips']} tract:{block_group['tract']}",
                },
                timeout=8,
            )
            rows = acs_resp.json()
            if len(rows) > 1:
                result["population_estimate"] = rows[1][0]
                result["households_estimate"] = rows[1][1]
        except Exception:
            pass

    return jsonify(result)


@app.route("/ask-ai", methods=["POST"])
def ask_ai():
    """Answer a free-text question about what to put in a given field."""
    if not anthropic_client:
        return jsonify({
            "error": "The AI helper isn't configured. Set the ANTHROPIC_API_KEY "
                     "environment variable on the server to enable it."
        }), 500

    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    field = (data.get("field") or "").strip()

    if not question:
        return jsonify({"error": "Please type a question."}), 400

    try:
        user_message = f"[Field currently in focus: {field or 'none specified'}]\n{question}"
        response = anthropic_client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=300,
            system=FIELD_HELP_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        answer = "".join(block.text for block in response.content if block.type == "text")
        return jsonify({"answer": answer.strip()})
    except Exception as e:
        return jsonify({"error": f"AI request failed: {str(e)}"}), 500


if __name__ == "__main__":
    # debug=True is fine for local development; turn off in production
    app.run(debug=True, host="0.0.0.0", port=5000)
