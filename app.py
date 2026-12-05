import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Update this filename to match your exact .pkl file name
MODEL_PATH = "ann2.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neural Network Prediction Portal</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }
        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #09090b 0%, #18181b 50%, #dc2626 100%);
            color: #f4f4f5;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem 1rem;
        }
        .container {
            width: 100%;
            max-width: 720px;
            background: rgba(18, 18, 21, 0.92);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 16px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.85), 0 0 30px rgba(220, 38, 38, 0.25);
            backdrop-filter: blur(12px);
        }
        .header {
            text-align: center;
            margin-bottom: 2rem;
        }
        .header h1 {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: -0.5px;
            background: linear-gradient(to right, #ffffff, #fca5a5);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        .header p {
            color: #a1a1aa;
            font-size: 0.95rem;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1.25rem;
        }
        @media (max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
        }
        .input-group {
            display: flex;
            flex-direction: column;
        }
        .input-group label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #d4d4d8;
            margin-bottom: 0.4rem;
        }
        .input-group input {
            background: #27272a;
            border: 1px solid #3f3f46;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            color: #ffffff;
            font-size: 0.95rem;
            transition: all 0.2s ease;
        }
        .input-group input:focus {
            outline: none;
            border-color: #ef4444;
            box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.25);
            background: #1f1f23;
        }
        .btn-submit {
            width: 100%;
            margin-top: 2rem;
            padding: 0.95rem;
            background: linear-gradient(90deg, #dc2626, #991b1b);
            color: #ffffff;
            border: none;
            border-radius: 8px;
            font-size: 1.05rem;
            font-weight: 600;
            cursor: pointer;
            letter-spacing: 0.5px;
            transition: transform 0.15s ease, box-shadow 0.2s ease;
            box-shadow: 0 10px 20px -5px rgba(220, 38, 38, 0.5);
        }
        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 25px -5px rgba(220, 38, 38, 0.7);
            background: linear-gradient(90deg, #ef4444, #b91c1c);
        }
        .btn-submit:active {
            transform: translateY(0);
        }
        .result-box {
            margin-top: 2rem;
            padding: 1.25rem;
            border-radius: 10px;
            background: rgba(220, 38, 38, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.4);
            text-align: center;
            animation: fadeIn 0.3s ease-in-out;
        }
        .result-box span {
            display: block;
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #fca5a5;
            margin-bottom: 0.35rem;
        }
        .result-box strong {
            font-size: 1.75rem;
            color: #ffffff;
        }
        .error-box {
            margin-top: 1.5rem;
            padding: 1rem;
            border-radius: 8px;
            background: rgba(127, 29, 29, 0.5);
            border: 1px solid #ef4444;
            color: #fecaca;
            text-align: center;
            font-size: 0.9rem;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>ANN Prediction Engine</h1>
            <p>Enter all 10 feature values below to generate a model prediction</p>
        </div>

        <form method="POST" action="/">
            <div class="form-grid">
                {% for i in range(1, 11) %}
                <div class="input-group">
                    <label for="feature_{{ i }}">Feature {{ i }}</label>
                    <input 
                        type="number" 
                        step="any" 
                        id="feature_{{ i }}" 
                        name="feature_{{ i }}" 
                        placeholder="0.00" 
                        value="{{ form_values[i-1] if form_values else '' }}"
                        required
                    >
                </div>
                {% endfor %}
            </div>
            <button type="submit" class="btn-submit">Predict Output</button>
        </form>

        {% if prediction is not none %}
        <div class="result-box">
            <span>Predicted Value</span>
            <strong>{{ prediction }}</strong>
        </div>
        {% endif %}

        {% if error %}
        <div class="error-box">
            {{ error }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    form_values = []

    if request.method == "POST":
        try:
            for i in range(1, 11):
                val = request.form.get(f"feature_{i}", "").strip()
                form_values.append(val)

            features = np.array([[float(x) for x in form_values]], dtype=np.float32)
            raw_pred = model.predict(features, verbose=0)
            prediction = f"{float(raw_pred[0][0]):.4f}"
        except Exception as e:
            error = f"Prediction error: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        error=error,
        form_values=form_values
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
