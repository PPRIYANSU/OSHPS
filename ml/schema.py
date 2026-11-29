"""Single source of truth for the prediction modules.

The same field definitions drive (1) the HTML forms, (2) the server-side
validation and (3) the column order used by the training scripts, so the
three can never drift apart.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class FieldSpec:
    name: str              # key used in JSON, SQLite and the trained pipeline
    label: str             # text shown to the user
    kind: str              # "int", "float" or "choice"
    unit: str = ""
    min: float | None = None
    max: float | None = None
    choices: tuple = ()    # ((value, label), ...) when kind == "choice"
    help: str = ""
    step: str = "1"


@dataclass(frozen=True)
class ModuleSpec:
    key: str
    title: str
    tagline: str
    fields: tuple
    target: str

    @property
    def feature_names(self):
        return [f.name for f in self.fields]


DIABETES = ModuleSpec(
    key="diabetes",
    title="Diabetes risk check",
    tagline="Eight routine measurements, compared with a public research dataset.",
    target="Outcome",
    fields=(
        FieldSpec("Age", "Age", "int", "years", 1, 120, help="Whole years."),
        FieldSpec("Pregnancies", "Number of pregnancies", "int", "", 0, 20,
                  help="Enter 0 if none or not applicable."),
        FieldSpec("Glucose", "Plasma glucose", "float", "mg/dL", 40, 500,
                  help="Glucose concentration (oral glucose tolerance test).", step="0.1"),
        FieldSpec("BloodPressure", "Diastolic blood pressure", "float", "mm Hg", 30, 200,
                  help="The lower of the two blood-pressure numbers.", step="0.1"),
        FieldSpec("SkinThickness", "Triceps skin-fold thickness", "float", "mm", 1, 100,
                  help="Measured by a clinician with a caliper.", step="0.1"),
        FieldSpec("Insulin", "2-hour serum insulin", "float", "µU/mL", 1, 900,
                  help="From a glucose tolerance test.", step="0.1"),
        FieldSpec("BMI", "Body mass index", "float", "kg/m²", 10, 80,
                  help="Weight in kg divided by height in metres squared.", step="0.1"),
        FieldSpec("DiabetesPedigreeFunction", "Diabetes pedigree function", "float", "",
                  0.01, 3.0, help="A score summarising family history of diabetes.", step="0.001"),
    ),
)

HEART = ModuleSpec(
    key="heart",
    title="Heart disease risk check",
    tagline="Eleven cardiac and exercise-test values, compared with a public research dataset.",
    target="HeartDisease",
    fields=(
        FieldSpec("Age", "Age", "int", "years", 1, 120, help="Whole years."),
        FieldSpec("Sex", "Gender", "choice", choices=((1, "Male"), (0, "Female"))),
        FieldSpec("ChestPainType", "Chest pain type", "choice",
                  choices=((1, "Typical angina"), (2, "Atypical angina"),
                           (3, "Non-anginal pain"), (4, "Asymptomatic"))),
        FieldSpec("RestingBP", "Resting blood pressure", "float", "mm Hg", 50, 260,
                  help="Systolic (upper) value at rest.", step="0.1"),
        FieldSpec("Cholesterol", "Serum cholesterol", "float", "mg/dL", 50, 700, step="0.1"),
        FieldSpec("FastingBS", "Fasting blood sugar above 120 mg/dL", "choice",
                  choices=((0, "No"), (1, "Yes"))),
        FieldSpec("RestingECG", "Resting ECG result", "choice",
                  choices=((0, "Normal"), (1, "ST-T wave abnormality"),
                           (2, "Left ventricular hypertrophy"))),
        FieldSpec("MaxHR", "Maximum heart rate achieved", "float", "bpm", 40, 250, step="1"),
        FieldSpec("ExerciseAngina", "Exercise-induced angina", "choice",
                  choices=((0, "No"), (1, "Yes"))),
        FieldSpec("Oldpeak", "ST depression (exercise vs rest)", "float", "mm", 0, 10,
                  help="Depression of the ST segment induced by exercise.", step="0.1"),
        FieldSpec("STSlope", "Slope of the peak-exercise ST segment", "choice",
                  choices=((1, "Upsloping"), (2, "Flat"), (3, "Downsloping"))),
    ),
)

MODULES = {m.key: m for m in (DIABETES, HEART)}

RISK_LOW = "Lower estimated risk"
RISK_HIGH = "Higher estimated risk"

# Fictitious, hand-written demonstration values. They are NOT patient data and
# are NOT chosen to force a particular model output.
SAMPLES = {
    "diabetes": [
        {"label": "Example A", "values": {"Age": 29, "Pregnancies": 1, "Glucose": 95,
         "BloodPressure": 70, "SkinThickness": 20, "Insulin": 80, "BMI": 24.5,
         "DiabetesPedigreeFunction": 0.25}},
        {"label": "Example B", "values": {"Age": 52, "Pregnancies": 5, "Glucose": 168,
         "BloodPressure": 86, "SkinThickness": 35, "Insulin": 250, "BMI": 36.4,
         "DiabetesPedigreeFunction": 0.85}},
    ],
    "heart": [
        {"label": "Example A", "values": {"Age": 38, "Sex": 0, "ChestPainType": 3,
         "RestingBP": 118, "Cholesterol": 190, "FastingBS": 0, "RestingECG": 0,
         "MaxHR": 172, "ExerciseAngina": 0, "Oldpeak": 0.0, "STSlope": 1}},
        {"label": "Example B", "values": {"Age": 61, "Sex": 1, "ChestPainType": 4,
         "RestingBP": 150, "Cholesterol": 286, "FastingBS": 1, "RestingECG": 2,
         "MaxHR": 108, "ExerciseAngina": 1, "Oldpeak": 2.6, "STSlope": 2}},
    ],
}
