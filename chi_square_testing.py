import pandas as pd
from scipy.stats import chi2_contingency


def perform_chi_square_analysis():

    try:

        # ==========================
        # Load Dataset
        # ==========================
        df = pd.read_csv("data/data_to_prep.csv")

        # Standardize column names
        df.columns = (
            df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )

        # ==========================
        # Create Categories
        # ==========================

        def categorise_anxiety(score):
            return 0 if score <= 20 else 1

        def categorise_depression(score):
            return 0 if score <= 30 else 1

        def categorise_sleep(score):
            return 0 if score <= 5 else 1

        def categorise_nomophobia(score):

            if score <= 60:
                return 0      # Mild

            elif score <= 100:
                return 1      # Moderate

            else:
                return 2      # Severe

        # ==========================
        # Create Severity Columns
        # ==========================

        df["anxiety_severity"] = (
            df["anxiety_score"]
            .apply(categorise_anxiety)
        )

        df["depression_severity"] = (
            df["depression_score"]
            .apply(categorise_depression)
        )

        df["sleep_quality_severity"] = (
            df["sleep_quality_score"]
            .apply(categorise_sleep)
        )

        df["nomophobia_severity"] = (
            df["nomophobia_score"]
            .apply(categorise_nomophobia)
        )

        # ==========================
        # Anxiety vs Nomophobia
        # ==========================

        anxiety_table = pd.crosstab(
            df["anxiety_severity"],
            df["nomophobia_severity"]
        )

        anxiety_chi2, anxiety_p, _, _ = chi2_contingency(
            anxiety_table
        )

        # ==========================
        # Depression vs Nomophobia
        # ==========================

        depression_table = pd.crosstab(
            df["depression_severity"],
            df["nomophobia_severity"]
        )

        depression_chi2, depression_p, _, _ = chi2_contingency(
            depression_table
        )

        # ==========================
        # Sleep vs Nomophobia
        # ==========================

        sleep_table = pd.crosstab(
            df["sleep_quality_severity"],
            df["nomophobia_severity"]
        )

        sleep_chi2, sleep_p, _, _ = chi2_contingency(
            sleep_table
        )

        return {
            "anxiety_chi2": round(anxiety_chi2, 4),
            "anxiety_p": "{:.4e}".format(anxiety_p),

            "depression_chi2": round(depression_chi2, 4),
            "depression_p": "{:.4e}".format(depression_p),

            "sleep_chi2": round(sleep_chi2, 4),
            "sleep_p": "{:.4e}".format(sleep_p)
        }

    except Exception as e:

        return {
            "anxiety_chi2": f"ERROR: {str(e)}",
            "anxiety_p": "",

            "depression_chi2": "",
            "depression_p": "",

            "sleep_chi2": "",
            "sleep_p": ""
        }