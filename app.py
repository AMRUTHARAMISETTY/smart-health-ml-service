from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# Load your trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json  # e.g., {"symptom1": 1, "symptom2": 0}
        input_features = [list(data.values())]
        prediction = model.predict(input_features)[0]
        return jsonify({"prediction": str(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(port=5000)
