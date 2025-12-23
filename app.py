from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import pickle, os
from PIL import Image

app = Flask(__name__)

# Load model & label mapping
model = load_model(r"C:\Users\Atharva\Desktop\Skin_Cancer_Project\skin_cancer_mobilenetv2.keras")
with open(r"C:\Users\Atharva\Desktop\Skin_Cancer_Project\label_mapping.pkl", "rb") as f:
    label_to_index = pickle.load(f)
index_to_label = {v: k for k, v in label_to_index.items()}

def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class] * 100
    result = index_to_label[predicted_class]

    return result, confidence

@app.route("/")
def home():
    return render_template("index.html")  # form for details + questions

@app.route("/upload", methods=["POST"])
def upload():
    # Collect patient details
    name = request.form["name"]
    age = request.form["age"]
    gender = request.form["gender"]

    q1 = request.form["q1"]
    q2 = request.form["q2"]
    q3 = request.form["q3"]
    q4 = request.form["q4"]
    q5 = request.form["q5"]

    # Save uploaded image
    file = request.files["image"]
    img_path = os.path.join("uploads", file.filename)
    file.save(img_path)

    # Predict
    result, confidence = predict_image(img_path)

    # Risk score (simple count of "Yes")
    risk_score = sum([q1=="Yes", q2=="Yes", q3=="Yes", q4=="Yes", q5=="Yes"])

    return render_template("result.html",
                           name=name, age=age, gender=gender,
                           result=result, confidence=confidence,
                           risk_score=risk_score)
if __name__ == "__main__":
    # create uploads folder if it doesn’t exist
    os.makedirs("uploads", exist_ok=True)
    # start the Flask development server
    app.run(debug=True, host="0.0.0.0", port=5000)
