from flask import Flask, render_template, request
from inference import predict_machine_failure

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static"
)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    probability = None

    if request.method == "POST":

        features = [

            int(request.form["type"]),

            float(request.form["air"]),

            float(request.form["process"]),

            float(request.form["speed"]),

            float(request.form["torque"]),

            float(request.form["wear"])

        ]

        pred, prob = predict_machine_failure(features)

        prediction = "Machine Failure" if pred == 1 else "No Machine Failure"

        probability = round(prob * 100, 2)

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability
    )


if __name__ == "__main__":
    app.run(debug=True)