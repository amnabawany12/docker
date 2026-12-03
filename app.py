
import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/student_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    study_hours = None

    if request.method == "POST":

        study_hours = float(request.form["study_hours"])

        result = model.predict([[study_hours]])

        prediction = round(float(result[0][0]), 2)

    return render_template(
        "index.html",
        prediction=prediction,
        study_hours=study_hours
    )


if __name__ == "__main__":
    app.run(debug=True)
