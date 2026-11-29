"""ValidationService: server-side validation of prediction input (never trust the browser)."""
import math

from ml.schema import MODULES


class ValidationService:
    MAX_TEXT_LEN = 20   # no legitimate numeric value is longer than this

    def validate(self, module_key, payload):
        """Return (clean_values, errors). `errors` maps field name -> message; empty means valid."""
        if module_key not in MODULES:
            return {}, {"_module": "Unknown prediction module."}
        if not isinstance(payload, dict):
            return {}, {"_form": "Request body must be a JSON object of field values."}

        clean, errors = {}, {}
        for spec in MODULES[module_key].fields:
            raw = payload.get(spec.name)
            if raw is None or (isinstance(raw, str) and raw.strip() == ""):
                errors[spec.name] = f"{spec.label} is required."
                continue
            if isinstance(raw, bool) or isinstance(raw, (list, dict)):
                errors[spec.name] = f"{spec.label} must be a number."
                continue
            if isinstance(raw, str) and len(raw.strip()) > self.MAX_TEXT_LEN:
                errors[spec.name] = f"{spec.label} is not a valid number."
                continue
            try:
                number = float(str(raw).strip())
            except (TypeError, ValueError):
                errors[spec.name] = f"{spec.label} must be a number."
                continue
            if not math.isfinite(number):
                errors[spec.name] = f"{spec.label} must be a finite number."
                continue

            if spec.kind == "choice":
                allowed = [value for value, _ in spec.choices]
                if number not in allowed:
                    errors[spec.name] = f"{spec.label}: choose one of the listed options."
                    continue
                clean[spec.name] = int(number)
                continue

            if spec.kind == "int" and number != int(number):
                errors[spec.name] = f"{spec.label} must be a whole number."
                continue
            if number < spec.min or number > spec.max:
                unit = f" {spec.unit}" if spec.unit else ""
                errors[spec.name] = (f"{spec.label} must be between {spec.min:g} and "
                                     f"{spec.max:g}{unit}.")
                continue
            clean[spec.name] = int(number) if spec.kind == "int" else number
        return clean, errors
