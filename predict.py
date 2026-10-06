import os
import joblib
import numpy as np
import pandas as pd


MODEL_PATH = os.path.join(
    "outputs",
    "models",
    "final_model.joblib"
)


def get_age_group(age):
    if 18 <= age <= 29:
        return "18-29"
    elif 30 <= age <= 39:
        return "30-39"
    elif 40 <= age <= 49:
        return "40-49"
    elif 50 <= age <= 59:
        return "50-59"
    else:
        return "60+"


def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def get_age():
    while True:
        try:
            age = int(input("Enter Age: "))

            if 18 <= age <= 100:
                return age

            print("Please enter an age between 18 and 100.")

        except ValueError:
            print("Please enter a valid whole number.")


def get_sex():
    while True:
        sex = input("Enter Sex (male/female): ").strip().lower()

        if sex in ["male", "female"]:
            return sex

        print("Please enter male or female.")


def get_bmi():
    while True:
        try:
            bmi = float(input("Enter BMI: "))

            if 10 <= bmi <= 80:
                return bmi

            print("Please enter a BMI between 10 and 80.")

        except ValueError:
            print("Please enter a valid number.")


def get_children():
    while True:
        try:
            children = int(input("Enter Children: "))

            if 0 <= children <= 20:
                return children

            print("Please enter a number between 0 and 20.")

        except ValueError:
            print("Please enter a valid whole number.")


def get_smoker():
    while True:
        smoker = input("Enter Smoker (yes/no): ").strip().lower()

        if smoker in ["yes", "no"]:
            return smoker

        print("Please enter yes or no.")


def get_region():
    valid_regions = [
        "northeast",
        "northwest",
        "southeast",
        "southwest"
    ]

    while True:
        region = input(
            "Enter Region (northeast/northwest/southeast/southwest): "
        ).strip().lower()

        if region in valid_regions:
            return region

        print("Please enter one of the four valid regions.")


def main():

    print("=" * 40)
    print("   MEDICAL INSURANCE COST PREDICTOR")
    print("=" * 40)
    print()

    # Load the existing trained final model
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Final model not found.")
        print(f"Expected location: {MODEL_PATH}")
        return

    model = joblib.load(MODEL_PATH)

    # Collect user input
    age = get_age()
    sex = get_sex()
    bmi = get_bmi()
    children = get_children()
    smoker = get_smoker()
    region = get_region()

    # Create the same engineered features used during training
    bmi_category = get_bmi_category(bmi)
    age_group = get_age_group(age)

    smoker_indicator = 1 if smoker == "yes" else 0

    bmi_smoker_interaction = bmi * smoker_indicator

    # Exact 9 features expected by the saved model pipeline
    input_data = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "bmi_smoker_interaction": bmi_smoker_interaction,
        "sex": sex,
        "smoker": smoker,
        "region": region,
        "bmi_category": bmi_category,
        "age_group": age_group
    }])

    # Predict
    prediction = model.predict(input_data)[0]

    # Validate prediction
    if not np.isfinite(prediction):
        print("ERROR: Invalid prediction returned by the model.")
        return

    prediction = max(0, float(prediction))

    # Display result
    print()
    print("-" * 40)
    print("Predicted Medical Insurance Cost:")
    print(f"${prediction:,.2f}")
    print("-" * 40)
    print()
    print("This is an estimated insurance cost,")
    print("not a guaranteed final medical bill.")


if __name__ == "__main__":
    main()