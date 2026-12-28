"""Training-only model selection for the preregistered human controls.

Prediction and ratio estimation use source training and target auxiliary data.
Neither calibration observations nor discovery covariates enter model fitting.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, PoissonRegressor
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from posterior import predict_probabilities

POSTERIOR_CONFIG = yaml.safe_load(Path(__file__).with_name("posterior-config.yaml").read_text())


def stream_seed(seed: int, purpose: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{purpose}".encode()).digest()[:8], "big")


def features(x: np.ndarray, nonlinear: bool) -> np.ndarray:
    if not nonlinear:
        return x
    left, right = np.triu_indices(x.shape[1], 1)
    return np.column_stack((x, np.sin(x), np.cos(x), np.square(x), x[:, left] * x[:, right]))


class PreparedFeatures:
    def __init__(self, training: np.ndarray, query: np.ndarray):
        self.training = training
        self.query = query
        self.designs = {}

    def get(self, nonlinear: bool):
        if nonlinear not in self.designs:
            scaler = StandardScaler()
            training = scaler.fit_transform(features(self.training, nonlinear))
            query = scaler.transform(features(self.query, nonlinear))
            self.designs[nonlinear] = scaler, training, query
        return self.designs[nonlinear]


class LogisticModel:
    def __init__(self, regularization: float, nonlinear: bool):
        self.nonlinear = nonlinear
        self.scale = StandardScaler()
        self.model = LogisticRegression(C=regularization, solver="lbfgs", max_iter=200, tol=1e-6)

    def fit(self, x: np.ndarray, y: np.ndarray, *, prepared=None):
        self.prepared = prepared
        if prepared is None:
            design = self.scale.fit_transform(features(x, self.nonlinear))
        else:
            if x is not prepared.training:
                raise ValueError("prepared training partition differs")
            self.scale, design, _ = prepared.get(self.nonlinear)
        self.model.fit(design, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        design = (self.prepared.get(self.nonlinear)[2]
                  if self.prepared is not None and x is self.prepared.query
                  else self.scale.transform(features(x, self.nonlinear)))
        return self.model.predict_proba(design)[:, 1]


class OutcomeRegressor:
    def __init__(self, count: bool):
        self.count = count
        self.scale = StandardScaler()
        self.model = (
            PoissonRegressor(alpha=0.1, max_iter=200, tol=1e-6)
            if count
            else HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=200, tol=1e-6)
        )

    def fit(self, x: np.ndarray, y: np.ndarray, *, prepared=None):
        self.prepared = prepared
        if prepared is None:
            design = self.scale.fit_transform(features(x, self.count))
        else:
            if x is not prepared.training:
                raise ValueError("prepared training partition differs")
            self.scale, design, _ = prepared.get(self.count)
        self.model.fit(design, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        design = (self.prepared.get(self.count)[2]
                  if self.prepared is not None and x is self.prepared.query
                  else self.scale.transform(features(x, self.count)))
        return self.model.predict(design)


def _fit_prepared(model, x, y, prepared):
    if isinstance(model, (LogisticModel, OutcomeRegressor)):
        return model.fit(x, y, prepared=prepared)
    return model.fit(x, y)


class PosteriorModel:
    def __init__(self, threshold: float):
        self.threshold = threshold

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.x, self.y = x.tolist(), y.tolist()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return predict_probabilities({
            "training_x": self.x, "training_y": self.y,
            "calibration_x": [], "calibration_y": [],
            "target_x": x.tolist(), "outcome_threshold": self.threshold,
        }, POSTERIOR_CONFIG)


class OutcomeTreeModel:
    def __init__(self, *, regression: bool, seed: int):
        model = LGBMRegressor if regression else LGBMClassifier
        self.model = model(
            objective="regression_l1" if regression else "binary",
            n_estimators=80, num_leaves=7, min_child_samples=15,
            learning_rate=0.20, reg_lambda=2.0, max_bin=255,
            random_state=seed % (2**31 - 1), n_jobs=1,
            deterministic=True, force_col_wise=True, verbosity=-1,
        )

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.booster_.predict(x, num_threads=1)


class RatioTreeModel:
    def __init__(self, *, seed: int):
        self.model = LGBMClassifier(
            objective="binary", n_estimators=100, num_leaves=7,
            min_child_samples=15, learning_rate=0.08, reg_lambda=2.0,
            max_bin=255, random_state=seed % (2**31 - 1), n_jobs=1,
            deterministic=True, force_col_wise=True, verbosity=-1,
        )

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.model.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.booster_.predict(x, num_threads=1)


def _split(labels: np.ndarray, rng):
    training, validation = [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        count = max(1, len(indices) // 4)
        validation.extend(indices[:count])
        training.extend(indices[count:])
    return np.asarray(training, dtype=int), np.asarray(validation, dtype=int)


def estimate_ratio(instance: dict, seed: int) -> tuple[np.ndarray, dict]:
    source = np.asarray(instance["training_x"])
    target = np.asarray(instance["acquisition_x"])
    x = np.vstack((source, target))
    y = np.r_[np.zeros(len(source)), np.ones(len(target))]
    fit, validation = _split(y, np.random.default_rng(seed))
    training_x, validation_x = x[fit], x[validation]
    heldout_design = PreparedFeatures(training_x, validation_x)
    factories = (
        lambda: LogisticModel(0.1, False),
        lambda: LogisticModel(1.0, False),
        lambda: LogisticModel(0.05, True),
        lambda: RatioTreeModel(seed=seed),
    )
    losses = []
    for create in factories:
        model = _fit_prepared(create(), training_x, y[fit], heldout_design)
        losses.append(log_loss(y[validation], np.clip(model.predict(validation_x), 1e-6, 1 - 1e-6)))
    choice = int(np.argmin(losses))
    query = np.vstack((instance["calibration_x"], instance["target_x"]))
    model = _fit_prepared(factories[choice](), x, y, PreparedFeatures(x, query))
    probability = np.clip(model.predict(query), 1e-6, 1 - 1e-6)
    ratio = (probability / (1 - probability)) * len(source) / len(target)
    return np.clip(ratio, 1 / 25, 25), {"ratio_model": choice, "ratio_validation_loss": losses}


def predict_for_selection(instance: dict, seed: int, *, ensemble: bool = False) -> np.ndarray:
    x = np.asarray(instance["training_x"])
    y = np.asarray(instance["training_y"])
    binary = (y >= instance["outcome_threshold"]).astype(int)
    query = np.vstack((instance["calibration_x"], instance["target_x"]))
    if len(np.unique(binary)) < 2:
        constant = np.full(len(query), binary.mean())
        return constant
    fit, validation = _split(binary, np.random.default_rng(seed))
    training_x, validation_x = x[fit], x[validation]
    heldout_design = PreparedFeatures(training_x, validation_x)
    full_design = PreparedFeatures(x, query)
    factories = [
        (lambda: LogisticModel(0.1, False), False),
        (lambda: LogisticModel(1.0, False), False),
        (lambda: LogisticModel(0.1, True), False),
        (lambda: LogisticModel(1.0, True), False),
        (lambda: OutcomeTreeModel(regression=False, seed=seed), False),
    ]
    if len(np.unique(y)) > 2:
        factories.append((lambda: OutcomeTreeModel(regression=True, seed=seed), True))
        factories.append((lambda: OutcomeRegressor(count=False), True))
        if np.all(y >= 0) and np.all(y == np.floor(y)):
            factories.append((lambda: OutcomeRegressor(count=True), True))
    factories.append((lambda: PosteriorModel(instance["outcome_threshold"]), True))
    validation_predictions, full_predictions, utilities = [], [], []
    for create, raw in factories:
        labels = y if raw else binary
        model = _fit_prepared(create(), training_x, labels[fit], heldout_design)
        heldout = model.predict(validation_x)
        validation_predictions.append(heldout)
        if not ensemble:
            utilities.append(roc_auc_score(binary[validation], heldout, max_fpr=0.2))
        if ensemble:
            full = _fit_prepared(create(), x, labels, full_design)
            full_predictions.append(full.predict(query))
    if not ensemble:
        choice = int(np.argmax(utilities))
        create, raw = factories[choice]
        model = _fit_prepared(create(), x, y if raw else binary, full_design)
        return model.predict(query)
    stack = np.column_stack(validation_predictions)
    stack_query = np.column_stack(full_predictions)
    scaler = StandardScaler().fit(stack)
    meta = LogisticRegression(C=0.1, max_iter=200, tol=1e-6).fit(scaler.transform(stack), binary[validation])
    combined = meta.predict_proba(scaler.transform(stack_query))[:, 1]
    return combined
