
import os
import joblib
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Lokasi model dan scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "logistic_regression_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "standard_scaler.pkl")

# Memuat model
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        try:
            age = float(request.form.get("age", ""))
            salary = float(request.form.get("salary", ""))

            if not np.isfinite(age) or not np.isfinite(salary):
                raise ValueError("Masukkan angka yang valid.")

            if age <= 0 or salary < 0:
                raise ValueError("Usia harus lebih dari 0 dan gaji tidak boleh negatif.")

            # Urutan fitur harus sama dengan saat training
            data = np.array([[age, salary]])
            data_scaled = scaler.transform(data)

            prediction = int(model.predict(data_scaled)[0])
            probabilities = model.predict_proba(data_scaled)[0]

            result = {
                "age": age,
                "salary": salary,
                "prediction": prediction,
                "label": "Membeli" if prediction == 1 else "Tidak Membeli",
                "prob_not": round(float(probabilities[0]) * 100, 2),
                "prob_yes": round(float(probabilities[1]) * 100, 2)
            }

        except (ValueError, TypeError):
            error = "Periksa kembali input. Masukkan usia dan estimasi gaji berupa angka."
        except Exception:
            error = "Terjadi kesalahan saat melakukan prediksi."

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
