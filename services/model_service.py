"""ModelService: loads the trained scikit-learn pipelines and runs inference."""
from pathlib import Path

import joblib
import pandas as pd

from ml.schema import MODULES, RISK_HIGH, RISK_LOW


class ModelNotAvailableError(Exception):
    """The trained model file is missing, unreadable or incompatible."""


class ModelService:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self._cache = {}   # module -> (mtime, bundle)

    def path_for(self, module_key):
        return self.model_dir / f"{module_key}_model.pkl"

    def _load(self, module_key):
        path = self.path_for(module_key)
        if not path.exists():
            raise ModelNotAvailableError(
                f"The {module_key} model has not been trained yet. "
                f"Run: python -m ml.train_{module_key}")
        mtime = path.stat().st_mtime
        cached = self._cache.get(module_key)
        if cached and cached[0] == mtime:
            return cached[1]
        try:
            bundle = joblib.load(path)     # trusted, locally trained file only
            if not {"pipeline", "feature_order", "model_name"} <= set(bundle):
                raise ValueError("bundle is missing required keys")
        except Exception as exc:
            raise ModelNotAvailableError(
                f"The {module_key} model file could not be loaded ({exc}). Re-train it.") from exc
        self._cache[module_key] = (mtime, bundle)
        return bundle

    def is_available(self, module_key):
        try:
            self._load(module_key)
            return True
        except ModelNotAvailableError:
            return False

    def info(self, module_key):
        """Metadata (no pipeline object) for the About page, or None if untrained."""
        try:
            bundle = self._load(module_key)
        except ModelNotAvailableError:
            return None
        return {k: v for k, v in bundle.items() if k != "pipeline"}

    def predict(self, module_key, clean):
        """Run the trained pipeline on validated values and return a result dict."""
        bundle = self._load(module_key)
        row = pd.DataFrame([[clean[name] for name in bundle["feature_order"]]],
                           columns=bundle["feature_order"])
        pipe = bundle["pipeline"]
        label = int(pipe.predict(row)[0])
        score = float(pipe.predict_proba(row)[0][1])    # uncalibrated model output
        return {
            "prediction_label": label,
            "risk_category": RISK_HIGH if label == 1 else RISK_LOW,
            "model_score": round(score, 4),
            "model_name": bundle["model_name"],
            "warnings": self._range_warnings(module_key, clean, bundle),
        }

    @staticmethod
    def _range_warnings(module_key, clean, bundle):
        """Flag inputs outside the range seen in the training data (extrapolation)."""
        notes = []
        labels = {f.name: f.label for f in MODULES[module_key].fields if f.kind != "choice"}
        for name, (lo, hi) in bundle.get("feature_ranges", {}).items():
            if name in labels and not (lo <= clean[name] <= hi):
                notes.append(f"{labels[name]} ({clean[name]:g}) is outside the range seen in the "
                             f"training data ({lo:g}–{hi:g}); treat this estimate with extra caution.")
        return notes
