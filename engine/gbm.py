"""Evaluate gradient boosted trees exported from scikit-learn as JSON.

The greenness and bird models are fitted with scikit-learn's
HistGradientBoostingRegressor (pipeline/greenness_report.py,
pipeline/birds_report.py) and exported with ``export`` so the engine needs
no pickled objects. A tree is a list of nodes
``[feature, threshold, missing_left, left, right, value, is_leaf]``. A value
x goes left when x <= threshold, and a missing value (None or NaN) goes
where the fit sent missing values.
"""

from __future__ import annotations

import math


def export(model, features: list[str]) -> dict:
    """JSON form of a fitted HistGradientBoostingRegressor (squared error or Poisson)."""
    trees = []
    for (pred,) in model._predictors:
        nodes = []
        for n in pred.nodes:
            nodes.append([int(n["feature_idx"]), float(n["num_threshold"]), bool(n["missing_go_to_left"]),
                          int(n["left"]), int(n["right"]), float(n["value"]), bool(n["is_leaf"])])
        trees.append(nodes)
    loss = model.loss if isinstance(model.loss, str) else type(model._loss).__name__
    return {"features": features, "baseline": float(model._baseline_prediction.ravel()[0]),
            "link": "log" if loss == "poisson" else "identity", "trees": trees}


def _tree(nodes: list, x: list) -> float:
    i = 0
    while True:
        f, thr, miss_left, left, right, value, leaf = nodes[i]
        if leaf:
            return value
        v = x[f]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            i = left if miss_left else right
        else:
            i = left if v <= thr else right


def predict(model: dict, inputs: dict) -> float:
    """Prediction for one row given as {feature: value}."""
    x = [inputs.get(f) for f in model["features"]]
    raw = model["baseline"] + sum(_tree(t, x) for t in model["trees"])
    return math.exp(raw) if model["link"] == "log" else raw
