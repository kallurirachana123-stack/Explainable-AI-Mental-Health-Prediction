import pandas as pd
import joblib
import shap
import numpy as np


# ==========================
# Load Models Once
# ==========================

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)

anxiety_model = joblib.load(
    "models/anxiety_model.pkl"
)

depression_model = joblib.load(
    "models/depression_model.pkl"
)

sleep_model = joblib.load(
    "models/sleep_model.pkl"
)


# ==========================
# Prediction Function
# ==========================

def predict_combined_features(form_data):

    data = pd.DataFrame([{

        # Behavioural Features
        "age": float(form_data["age"]),
        "sex": int(form_data["gender"]),
        "grade_point_average": float(
            form_data["cgpa"]
        ),
        "time_of_use_of_the_cellular": int(
            form_data["phone_usage"]
        ),
        "time_of_internet_use": int(
            form_data["internet_usage"]
        ),
        "sq4_effective_sleep_hours": float(
            form_data["sleep_hours"]
        ),
        # Anxiety
        "aq1": int(form_data["aq1"]),
        "aq2": int(form_data["aq2"]),
        "aq3": int(form_data["aq3"]),
        "aq4": int(form_data["aq4"]),
        "aq5": int(form_data["aq5"]),
        "aq6": int(form_data["aq6"]),
        "aq7": int(form_data["aq7"]),
        "aq8": int(form_data["aq8"]),
        "aq9": int(form_data["aq9"]),
        "aq10": int(form_data["aq10"]),

        # Depression
        "dq1": int(form_data["dq1"]),
        "dq2": int(form_data["dq2"]),
        "dq3": int(form_data["dq3"]),
        "dq4": int(form_data["dq4"]),
        "dq5": int(form_data["dq5"]),
        "dq6": int(form_data["dq6"]),
        "dq7": int(form_data["dq7"]),
        "dq8": int(form_data["dq8"]),
        "dq9_lonely": int(form_data["dq9_lonely"]),
        "dq10": int(form_data["dq10"]),
        "dq11": int(form_data["dq11"]),
        "dq12_worrying": int(form_data["dq12_worrying"]),
        "dq13": int(form_data["dq13"]),
        "dq14": int(form_data["dq14"]),
        "dq15": int(form_data["dq15"]),

        # Sleep
        "sq1": float(form_data["sq1"]),
        "sq2": float(form_data["sq2"]),
        "sq3": float(form_data["sq3"]),

        "sq5a": int(form_data["sq5a"]),
        "sq5b": int(form_data["sq5b"]),
        "sq5c": int(form_data["sq5c"]),
        "sq5d": int(form_data["sq5d"]),
        "sq5e": int(form_data["sq5e"]),
        "sq5f": int(form_data["sq5f"]),
        "sq5g": int(form_data["sq5g"]),
        "sq5h": int(form_data["sq5h"]),
        "sq5i": int(form_data["sq5i"]),
        "sq5j": int(form_data["sq5j"]),

        "sq6": int(form_data["sq6"]),
        "sq7": int(form_data["sq7"]),
        "sq8": int(form_data["sq8"]),
        "sq9": int(form_data["sq9"]),

        # Nomophobia Questions
        "nq1": int(form_data["nq1"]),
        "nq2": int(form_data["nq2"]),
        "nq3": int(form_data["nq3"]),
        "nq4": int(form_data["nq4"]),
        "nq5": int(form_data["nq5"]),
        "nq6": int(form_data["nq6"]),
        "nq7": int(form_data["nq7"]),
        "nq8": int(form_data["nq8"]),
        "nq9": int(form_data["nq9"]),
        "nq10": int(form_data["nq10"]),
        "nq11": int(form_data["nq11"]),
        "nq12": int(form_data["nq12"]),
        "nq13": int(form_data["nq13"]),
        "nq14": int(form_data["nq14"]),
        "nq15": int(form_data["nq15"]),
        "nq16": int(form_data["nq16"]),
        "nq17": int(form_data["nq17"]),
        "nq18": int(form_data["nq18"]),
        "nq19": int(form_data["nq19"]),
        "nq20": int(form_data["nq20"])

    }])
    
    # ==========================
    # Preprocess
    # ==========================
    processed_data = preprocessor.transform(data)
    
    feature_names = preprocessor.get_feature_names_out()

    # ==========================
    # Predictions
    # ==========================

    anxiety_pred = anxiety_model.predict(
        processed_data
    )[0]

    depression_pred = depression_model.predict(
        processed_data
    )[0]

    sleep_pred = sleep_model.predict(
        processed_data
    )[0]

    clean_names = {

        # Behavioural
        "num__age": "Age",
        "cat__sex_1": "Gender",
        "num__grade_point_average": "CGPA",
        "num__time_of_use_of_the_cellular": "Phone Usage",
        "num__time_of_internet_use": "Internet Usage",
        "num__sq4_effective_sleep_hours": "Sleep Hours",

        "num__sq1": "Bed Time",
        "num__sq2": "Sleep Latency",
        "num__sq3": "Wake Up Time",

        # Anxiety
        "extra__aq1": "Sudden Fright",
        "extra__aq2": "Feeling Afraid",
        "extra__aq3": "Feeling Weak",
        "extra__aq4": "Restlessness",
        "extra__aq5": "Heart Racing",
        "extra__aq6": "Trembling",
        "extra__aq7": "Feeling Trapped",
        "extra__aq8": "Headaches",
        "extra__aq9": "Panic",
        "extra__aq10": "Cannot Relax",

        # Depression
        "extra__dq1": "Low Energy",
        "extra__dq2": "Guilt",
        "extra__dq3": "Cries Easily",
        "extra__dq4": "Loss of Interest",
        "extra__dq5": "Poor Appetite",
        "extra__dq6": "Sleep Problems",
        "extra__dq7": "Hopelessness",
        "extra__dq8": "Sadness",
        "extra__dq9_lonely": "Loneliness",
        "extra__dq10": "Suicidal Thoughts",
        "extra__dq11": "Feeling Trapped",
        "extra__dq12_worrying": "Excessive Worrying",
        "extra__dq13": "No Interest",
        "extra__dq14": "Everything Effortful",
        "extra__dq15": "Worthlessness",

        # Sleep
        "extra__sq5a": "Difficulty Falling Asleep",
        "extra__sq5b": "Wake During Night",
        "extra__sq5c": "Bathroom Visits",
        "extra__sq5d": "Breathing Problems",
        "extra__sq5e": "Snoring",
        "extra__sq5f": "Feeling Cold",
        "extra__sq5g": "Feeling Hot",
        "extra__sq5h": "Nightmares",
        "extra__sq5i": "Sleep Disturbance",
        "extra__sq5j": "Other Disturbances",
        "extra__sq6": "Sleep Medication",
        "extra__sq7": "Daytime Sleepiness",
        "extra__sq8": "Motivation Problems",
        "extra__sq9": "Sleep Quality",

        # Nomophobia
        "extra__nq1": "Access Information",
        "extra__nq2": "Check Information",
        "extra__nq3": "Access News",
        "extra__nq4": "Use Smartphone Apps",
        "extra__nq5": "Battery Runs Out",
        "extra__nq6": "Run Out Of Credit",
        "extra__nq7": "Lost Data Signal",
        "extra__nq8": "Stranded Without Phone",
        "extra__nq9": "Urge To Check Phone",
        "extra__nq10": "Contact Family/Friends",
        "extra__nq11": "Friends Can't Contact",
        "extra__nq12": "Receive Calls/Texts",
        "extra__nq13": "Not In Contact",
        "extra__nq14": "Missed Contacts",
        "extra__nq15": "Constant Contact",
        "extra__nq16": "Online Identity",
        "extra__nq17": "Social Media Updates",
        "extra__nq18": "Check Notifications",
        "extra__nq19": "Check Email",
        "extra__nq20": "Without Smartphone"
    }

    # ==========================
    # Anxiety SHAP
    # ==========================

    anxiety_explainer = shap.TreeExplainer(anxiety_model)
    anxiety_shap = anxiety_explainer.shap_values(processed_data)
    
    anxiety_values = anxiety_shap[0, :, 1]

    anxiety_importance = np.abs(anxiety_values)
    anxiety_top = np.argsort(
        anxiety_importance
    )[::-1][:2]

    anxiety_explanation = []

    for idx in anxiety_top:
        feature = clean_names.get(
            feature_names[idx],
            feature_names[idx]
        )
        anxiety_explanation.append(feature)


    # ==========================
    # Depression SHAP
    # ==========================

    depression_explainer = shap.TreeExplainer(depression_model)
    depression_shap = depression_explainer.shap_values(processed_data)

    depression_values = depression_shap[0, :, 1]

    depression_importance = np.abs(depression_values)
    depression_top = np.argsort(
        depression_importance
    )[::-1][:2]

    depression_explanation = []

    for idx in depression_top:
        feature = clean_names.get(
            feature_names[idx],
            feature_names[idx]
        )
        depression_explanation.append(feature)
    
    # ==========================
    # Sleep SHAP
    # ==========================

    sleep_explanation = []
    # ==========================
    # Combine All Features
    # ==========================

    all_factors = (
    anxiety_explanation +
    depression_explanation 
)

    combined_explanation = []

    for factor in all_factors:
        if factor not in combined_explanation:
            combined_explanation.append(factor)

    combined_explanation = combined_explanation[:3]
    # ==========================
    # Convert Labels
    # ==========================

    anxiety_result = (
        "High"
        if anxiety_pred == 1
        else "Low"
    )

    depression_result = (
        "High"
        if depression_pred == 1
        else "Low"
    )

    sleep_result = (
        "Poor"
        if sleep_pred == 1
        else "Good"
    )
    
    # ==========================
    # Nomophobia Score
    # ==========================

    nomophobia_score = sum(
        int(form_data[f"nq{i}"])
        for i in range(1, 21)
    )

    if nomophobia_score <= 60:
        nomophobia_level = "Mild"
    elif nomophobia_score <= 100:
        nomophobia_level = "Moderate"
    else:
        nomophobia_level = "Severe"

    # ==========================
    # Return Results
    # ==========================

    return {
    "anxiety_score": form_data["anxiety_score"],
    "anxiety": anxiety_result,

    "depression_score": form_data["depression_score"],
    "depression": depression_result,

    "sleep_quality_score": form_data["sleep_quality_score"],
    "sleep": sleep_result,

    "nomophobia_score": nomophobia_score,
    "nomophobia": nomophobia_level,

    "combined_explanation": combined_explanation
}