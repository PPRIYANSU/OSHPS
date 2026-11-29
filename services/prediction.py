"""PredictionService: orchestrates validate -> predict -> save for one assessment."""


class ValidationFailed(Exception):
    def __init__(self, errors):
        super().__init__("Input validation failed")
        self.errors = errors


class PredictionService:
    def __init__(self, validator, models, db):
        self.validator, self.models, self.db = validator, models, db

    def assess(self, module_key, payload):
        """Validate input, run the ML model, store the assessment and return the saved record."""
        clean, errors = self.validator.validate(module_key, payload)
        if errors:
            raise ValidationFailed(errors)
        result = self.models.predict(module_key, clean)      # may raise ModelNotAvailableError
        new_id = self.db.insert_assessment(module_key, clean, result)   # may raise DatabaseError
        return self.db.get_assessment(new_id)
