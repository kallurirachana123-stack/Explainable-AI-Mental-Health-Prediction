import pandas as pd
import numpy as np
import joblib
import os

from scipy.stats import zscore

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE


# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("data/data_to_prep.csv")

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# ==========================
# Remove Questionnaire Columns
# ==========================

df_removed_questionnaires = df.drop(columns=[
    'c1','c2','c3','c4','c5','c6','c7'
])
# ==========================
# Convert Time Columns
# ==========================

for col in ["sq1", "sq3"]:
    df_removed_questionnaires[col] = (
        pd.to_datetime(
            df_removed_questionnaires[col],
            format="%H:%M"
        ).dt.hour
        +
        pd.to_datetime(
            df_removed_questionnaires[col],
            format="%H:%M"
        ).dt.minute / 60
    )

# ==========================
# Target Creation
# ==========================

def categorise_anxiety(score):
    return 0 if score <= 20 else 1

def categorise_depression(score):
    return 0 if score <= 30 else 1

def categorise_sleep_quality(score):
    return 0 if score <= 16 else 1


df_removed_questionnaires["anxiety_severity"] = (
    df_removed_questionnaires["anxiety_score"]
    .apply(categorise_anxiety)
)

df_removed_questionnaires["depression_severity"] = (
    df_removed_questionnaires["depression_score"]
    .apply(categorise_depression)
)

df_removed_questionnaires["sleep_quality_score"] = (

    df_removed_questionnaires["sq5a"] +
    df_removed_questionnaires["sq5b"] +
    df_removed_questionnaires["sq5c"] +
    df_removed_questionnaires["sq5d"] +
    df_removed_questionnaires["sq5e"] +
    df_removed_questionnaires["sq5f"] +
    df_removed_questionnaires["sq5g"] +
    df_removed_questionnaires["sq5h"] +
    df_removed_questionnaires["sq5i"] +
    df_removed_questionnaires["sq5j"] +

    df_removed_questionnaires["sq6"] +
    df_removed_questionnaires["sq7"] +
    df_removed_questionnaires["sq8"] +
    df_removed_questionnaires["sq9"]

)

df_removed_questionnaires["sleep_quality_severity"] = (
    df_removed_questionnaires["sleep_quality_score"]
    .apply(categorise_sleep_quality)
)

# ==========================
# Remove Outliers
# ==========================

df_removed_questionnaires = df_removed_questionnaires[
    (np.abs(zscore(df_removed_questionnaires["age"])) < 3)
]

# ==========================
# Feature Columns
# ==========================

combined_features = [

    # Behavioural
    'age',
    'sex',
    'grade_point_average',
    'time_of_use_of_the_cellular',
    'time_of_internet_use',
    'sq4_effective_sleep_hours',

    # Anxiety
    'aq1','aq2','aq3','aq4','aq5',
    'aq6','aq7','aq8','aq9','aq10',

    # Depression
    'dq1','dq2','dq3','dq4','dq5',
    'dq6','dq7','dq8','dq9_lonely','dq10',
    'dq11','dq12_worrying','dq13','dq14','dq15',

    # Sleep
    'sq1','sq2','sq3',
    'sq5a','sq5b','sq5c','sq5d',
    'sq5e','sq5f','sq5g','sq5h',
    'sq5i','sq5j',
    'sq6','sq7','sq8','sq9',

    # Nomophobia

    'nq1','nq2','nq3','nq4','nq5',
    'nq6','nq7','nq8','nq9','nq10',
    'nq11','nq12','nq13','nq14','nq15',
    'nq16','nq17','nq18','nq19','nq20'
]

X = df_removed_questionnaires[combined_features]

# ==========================
# Targets
# ==========================

y_anxiety = df_removed_questionnaires["anxiety_severity"]

y_depression = (
    df_removed_questionnaires["depression_severity"]
)

y_sleep = (
    df_removed_questionnaires["sleep_quality_severity"]
)

# ==========================
# Preprocessing
# ==========================

numerical_cols = [
    'age',
    'grade_point_average',
    'time_of_use_of_the_cellular',
    'time_of_internet_use',
    'sq1',
    'sq2',
    'sq3',
    'sq4_effective_sleep_hours'
]

categorical_cols = [
    'sex'
]

extra_cols = [

    # Anxiety
    'aq1','aq2','aq3','aq4','aq5',
    'aq6','aq7','aq8','aq9','aq10',

    # Depression
    'dq1','dq2','dq3','dq4','dq5',
    'dq6','dq7','dq8','dq9_lonely','dq10',
    'dq11','dq12_worrying','dq13','dq14','dq15',

    # Sleep
    'sq5a','sq5b','sq5c','sq5d',
    'sq5e','sq5f','sq5g','sq5h',
    'sq5i','sq5j',
    'sq6','sq7','sq8','sq9',

    # Nomophobia
    'nq1','nq2','nq3','nq4','nq5',
    'nq6','nq7','nq8','nq9','nq10',
    'nq11','nq12','nq13','nq14','nq15',
    'nq16','nq17','nq18','nq19','nq20'
]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "onehot",
        OneHotEncoder(
            drop="first",
            handle_unknown="ignore"
        )
    )
])

extra_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, numerical_cols),
    ("cat", cat_pipeline, categorical_cols),
    ("extra", extra_pipeline, extra_cols)
])

X_processed = preprocessor.fit_transform(X)

# ==========================
# Save Preprocessor
# ==========================

os.makedirs("models", exist_ok=True)

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

# ==========================
# Anxiety Model
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y_anxiety,
    test_size=0.2,
    random_state=42,
    stratify=y_anxiety
)

smote = SMOTE(random_state=42)

X_train_res, y_train_res = smote.fit_resample(
    X_train,
    y_train
)

anxiety_model = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    random_state=42
)

anxiety_model.fit(
    X_train_res,
    y_train_res
)

joblib.dump(
    anxiety_model,
    "models/anxiety_model.pkl"
)

# ==========================
# Depression Model
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y_depression,
    test_size=0.2,
    random_state=42,
    stratify=y_depression
)

X_train_res, y_train_res = smote.fit_resample(
    X_train,
    y_train
)

depression_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=2,
    random_state=42
)

depression_model.fit(
    X_train_res,
    y_train_res
)

joblib.dump(
    depression_model,
    "models/depression_model.pkl"
)

# ==========================
# Sleep Model
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_processed,
    y_sleep,
    test_size=0.2,
    random_state=42,
    stratify=y_sleep
)

X_train_res, y_train_res = smote.fit_resample(
    X_train,
    y_train
)

sleep_model = XGBClassifier(
    learning_rate=0.05,
    max_depth=3,
    n_estimators=200,
    eval_metric="logloss",
    base_score=0.5
)

sleep_model.fit(
    X_train_res,
    y_train_res
)

joblib.dump(
    sleep_model,
    "models/sleep_model.pkl"
)

print("\nModels Saved Successfully!\n")
print("anxiety_model.pkl")
print("depression_model.pkl")
print("sleep_model.pkl")
print("preprocessor.pkl")