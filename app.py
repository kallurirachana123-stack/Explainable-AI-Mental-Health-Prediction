from flask import (
    Flask,
    render_template,
    request,
    session,
    redirect
)

from combined_features import (
    predict_combined_features
)

app = Flask(__name__)

app.secret_key = "nomophobia_project"

@app.route("/")
def home():

    return render_template(
        "index.html"
    )

# ==========================================
# Behavioural Features Page
# ==========================================
@app.route("/behavioural", methods=["GET", "POST"])
def behavioural():

    result = None

    if request.method == "POST":

        age = int(request.form["age"])
        gender = int(request.form["gender"])
        cgpa = float(request.form["cgpa"])

        phone_usage = int(
            request.form["phone_usage"]
        )

        internet_usage = int(
            request.form["internet_usage"]
        )

        sleep_hours = int(
            request.form["sleep_hours"]
        )
        aq1 = int(request.form["aq1"])
        aq2 = int(request.form["aq2"])
        aq3 = int(request.form["aq3"])
        aq4 = int(request.form["aq4"])
        aq5 = int(request.form["aq5"])
        aq6 = int(request.form["aq6"])
        aq7 = int(request.form["aq7"])
        aq8 = int(request.form["aq8"])
        aq9 = int(request.form["aq9"])
        aq10 = int(request.form["aq10"])
        # ==========================
        # Anxiety Score
        # ==========================

        anxiety_score = (
            aq1 + aq2 + aq3 + aq4 + aq5 +
            aq6 + aq7 + aq8 + aq9 + aq10
        )

        if anxiety_score <= 20:
            anxiety = "Low"
        else:
            anxiety = "High"

        dq1 = int(request.form["dq1"])
        dq2 = int(request.form["dq2"])
        dq3 = int(request.form["dq3"])
        dq4 = int(request.form["dq4"])
        dq5 = int(request.form["dq5"])
        dq6 = int(request.form["dq6"])
        dq7 = int(request.form["dq7"])
        dq8 = int(request.form["dq8"])
        dq9_lonely = int(request.form["dq9_lonely"])
        dq10 = int(request.form["dq10"])
        dq11 = int(request.form["dq11"])
        dq12_worrying = int(request.form["dq12_worrying"])
        dq13 = int(request.form["dq13"])
        dq14 = int(request.form["dq14"])
        dq15 = int(request.form["dq15"])
        # ==========================
        # Depression Score
        # ==========================

        depression_score = (
            dq1 + dq2 + dq3 + dq4 + dq5 +
            dq6 + dq7 + dq8 + dq9_lonely +
            dq10 + dq11 + dq12_worrying +
            dq13 + dq14 + dq15
        )

        if depression_score <= 30:
            depression = "Low"
        else:
            depression = "High"

        from datetime import datetime

        sq1 = request.form["sq1"]
        sq2 = float(request.form["sq2"])
        sq3 = request.form["sq3"]

        sq1 = (
            datetime.strptime(sq1, "%H:%M").hour +
            datetime.strptime(sq1, "%H:%M").minute / 60
        )

        sq3 = (
            datetime.strptime(sq3, "%H:%M").hour +
            datetime.strptime(sq3, "%H:%M").minute / 60
        )

        sq5a = int(request.form["sq5a"])
        sq5b = int(request.form["sq5b"])
        sq5c = int(request.form["sq5c"])
        sq5d = int(request.form["sq5d"])
        sq5e = int(request.form["sq5e"])
        sq5f = int(request.form["sq5f"])
        sq5g = int(request.form["sq5g"])
        sq5h = int(request.form["sq5h"])
        sq5i = int(request.form["sq5i"])
        sq5j = int(request.form["sq5j"])

        sq6 = int(request.form["sq6"])
        sq7 = int(request.form["sq7"])
        sq8 = int(request.form["sq8"])
        sq9 = int(request.form["sq9"])
        # ==========================
        # Sleep Hour Points
        # ==========================

        if sleep_hours >= 8:
            sleep_hour_points = 0
        elif sleep_hours >= 7:
            sleep_hour_points = 1
        elif sleep_hours >= 6:
            sleep_hour_points = 2
        elif sleep_hours >= 5:
            sleep_hour_points = 3
        elif sleep_hours >= 4:
            sleep_hour_points = 4
        else:
            sleep_hour_points = 5
        
        # ==========================
        # Sleep Quality Score
        # ==========================

        sleep_quality_score = (
            sleep_hour_points +
            sq5a + sq5b + sq5c + sq5d +
            sq5e + sq5f + sq5g + sq5h +
            sq5i + sq5j +
            sq6 + sq7 + sq8 + sq9
        )

        if sleep_quality_score <= 16:
            sleep = "Good"
        else:
            sleep = "Poor"

        if phone_usage + sleep_hours > 24:

            return render_template(
                "behavioural.html",
                error="Phone Usage Hours and Sleep Hours together cannot exceed 24 hours."
            )
        
        if internet_usage > phone_usage:
            return render_template(
                "behavioural.html",
                error="Internet usage hours cannot exceed phone usage hours."
            )
        
        session["behavioural_data"] = {
            # Behavioural
            "age": age,
            "gender": gender,
            "cgpa": cgpa,
            "phone_usage": phone_usage,
            "internet_usage": internet_usage,
            "sleep_hours": sleep_hours,

            # Anxiety Questions
            "aq1": aq1,
            "aq2": aq2,
            "aq3": aq3,
            "aq4": aq4,
            "aq5": aq5,
            "aq6": aq6,
            "aq7": aq7,
            "aq8": aq8,
            "aq9": aq9,
            "aq10": aq10,

            # Depression Questions
            "dq1": dq1,
            "dq2": dq2,
            "dq3": dq3,
            "dq4": dq4,
            "dq5": dq5,
            "dq6": dq6,
            "dq7": dq7,
            "dq8": dq8,
            "dq9_lonely": dq9_lonely,
            "dq10": dq10,
            "dq11": dq11,
            "dq12_worrying": dq12_worrying,
            "dq13": dq13,
            "dq14": dq14,
            "dq15": dq15,

            # Sleep Questions
            "sq1": sq1,
            "sq2": sq2,
            "sq3": sq3,
            "sq5a": sq5a,
            "sq5b": sq5b,
            "sq5c": sq5c,
            "sq5d": sq5d,
            "sq5e": sq5e,
            "sq5f": sq5f,
            "sq5g": sq5g,
            "sq5h": sq5h,
            "sq5i": sq5i,
            "sq5j": sq5j,
            "sq6": sq6,
            "sq7": sq7,
            "sq8": sq8,
            "sq9": sq9,

            "anxiety_score": anxiety_score,
            "depression_score": depression_score,
            "sleep_quality_score": sleep_quality_score,
        }

        result = {
            "anxiety_score": anxiety_score,
            "anxiety": anxiety,

            "depression_score": depression_score,
            "depression": depression,

            "sleep_quality_score": sleep_quality_score,
            "sleep": sleep
        }

    return render_template(
        "behavioural.html",
        result=result
    )

# ==========================================
# Nomophobia Page
# ==========================================
@app.route("/nomophobia", methods=["GET", "POST"])
def nomophobia():

    result = None

    if request.method == "POST":

        total_score = 0

        for i in range(1, 21):

            total_score += int(
                request.form[f"nq{i}"]
            )

        if total_score <= 60:

            level = "Mild"

        elif total_score <= 100:

            level = "Moderate"

        else:

            level = "Severe"

        result = {
            "score": total_score,
            "level": level
        }
        
        session["nomophobia_data"] = {}

        for i in range(1, 21):

            session["nomophobia_data"][f"nq{i}"] = (
                request.form[f"nq{i}"]
            )

    return render_template(
        "nomophobia.html",
        result=result
    )

import traceback
# ==========================================
# Combined Features Prediction
# ==========================================

@app.route("/combined")
def combined():

    result = None

    behavioural_data = session.get(
        "behavioural_data"
    )

    nomophobia_data = session.get(
        "nomophobia_data"
    )

    if behavioural_data and nomophobia_data:

        combined_data = {}

        combined_data.update(
            behavioural_data
        )

        combined_data.update(
            nomophobia_data
        )

        try:

            result = predict_combined_features(
                combined_data
            )

        

        except Exception as e:
            traceback.print_exc()

            result = {
                "anxiety": "Error",
                "depression": "Error",
                "sleep": str(e),
                "combined_explanation": []
            }

    return render_template(
        "combined.html",
        result=result
    )

# ==========================================
# Run Application
# ==========================================
if __name__ == "__main__":
    app.run(
        debug=True
    )