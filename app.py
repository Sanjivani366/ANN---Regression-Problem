import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Update this filename to match your exact .pkl file name
MODEL_PATH = "model.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Credit Balance Predictor</title>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        }
        body {
            min-height: 100vh;
            background-color: #000000;
            color: #f5f5f5;
            padding: 2rem 1.5rem;
        }
        .page-wrapper {
            max-width: 1120px;
            margin: 0 auto;
        }
        .top-header {
            text-align: center;
            margin-bottom: 2.25rem;
        }
        .top-header h1 {
            font-size: 2.4rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: -0.5px;
            margin-bottom: 0.45rem;
        }
        .top-header p {
            color: #a3a3a3;
            font-size: 0.98rem;
        }
        .main-grid {
            display: grid;
            grid-template-columns: 1.55fr 1fr;
            gap: 1.5rem;
            align-items: stretch;
        }
        @media (max-width: 900px) {
            .main-grid {
                grid-template-columns: 1fr;
            }
        }
        .card {
            background-color: #0a0a0a;
            border: 1px solid #262626;
            border-radius: 14px;
            padding: 1.6rem;
            box-shadow: 0 18px 36px rgba(0, 0, 0, 0.85);
        }
        .card-title {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 1.1rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 1.35rem;
        }
        .card-title::before {
            content: "";
            width: 4px;
            height: 18px;
            border-radius: 4px;
            background-color: #ffffff;
            display: inline-block;
        }
        .fields-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem 1.25rem;
        }
        @media (max-width: 600px) {
            .fields-grid {
                grid-template-columns: 1fr;
            }
        }
        .field-group {
            display: flex;
            flex-direction: column;
        }
        .field-group label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #d4d4d4;
            margin-bottom: 0.4rem;
        }
        .field-group input,
        .field-group select {
            background-color: #111111;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
            padding: 0.68rem 0.85rem;
            color: #ffffff;
            font-size: 0.95rem;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .field-group input:focus,
        .field-group select:focus {
            outline: none;
            border-color: #ffffff;
            box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.15);
        }
        .csv-row {
            margin-top: 1.1rem;
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }
        .csv-row label {
            font-size: 0.8rem;
            color: #a3a3a3;
        }
        .csv-controls {
            display: flex;
            gap: 0.6rem;
        }
        .csv-controls input {
            flex: 1;
            background-color: #111111;
            border: 1px solid #2a2a2a;
            border-radius: 8px;
            padding: 0.58rem 0.8rem;
            color: #e5e5e5;
            font-size: 0.85rem;
        }
        .csv-controls input:focus {
            outline: none;
            border-color: #ffffff;
        }
        .btn-apply {
            background-color: #171717;
            color: #ffffff;
            border: 1px solid #3f3f46;
            border-radius: 8px;
            padding: 0 0.95rem;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
            transition: background-color 0.2s ease;
        }
        .btn-apply:hover {
            background-color: #262626;
        }
        .btn-predict {
            width: 100%;
            margin-top: 1.25rem;
            padding: 0.85rem;
            background-color: #ffffff;
            color: #000000;
            border: none;
            border-radius: 8px;
            font-size: 0.98rem;
            font-weight: 700;
            cursor: pointer;
            transition: opacity 0.2s ease, transform 0.15s ease;
        }
        .btn-predict:hover {
            opacity: 0.9;
            transform: translateY(-1px);
        }
        .prediction-panel {
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 100%;
        }
        .result-display {
            background-color: #111111;
            border: 1px solid #262626;
            border-radius: 12px;
            padding: 2rem 1.25rem;
            text-align: center;
            min-height: 175px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
        }
        .result-label {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 1.5px;
            text-transform: uppercase;
            color: #a3a3a3;
            margin-bottom: 0.7rem;
        }
        .result-value {
            font-size: 2.1rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 0.45rem;
        }
        .result-sub {
            font-size: 0.75rem;
            letter-spacing: 1.2px;
            text-transform: uppercase;
            color: #737373;
        }
        .nn-visual {
            margin-top: 1.5rem;
            padding-top: 0.5rem;
            display: flex;
            justify-content: center;
        }
        .nn-visual svg {
            width: 100%;
            max-width: 340px;
            height: auto;
        }
        .error-msg {
            margin-top: 1rem;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            background-color: #1c0a0a;
            border: 1px solid #7f1d1d;
            color: #fca5a5;
            font-size: 0.85rem;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="page-wrapper">
        <div class="top-header">
            <h1>Credit Balance Predictor</h1>
            <p>Enter the customer details and the trained neural network will estimate their credit card balance instantly.</p>
        </div>

        <form method="POST" action="/" id="predictForm">
            <div class="main-grid">
                <!-- Left Card: Input Features -->
                <div class="card">
                    <div class="card-title">Input Features</div>

                    <div class="fields-grid">
                        <div class="field-group">
                            <label for="income">Income (in $1000s)</label>
                            <input type="number" step="any" id="income" name="income" value="{{ vals.income }}" required>
                        </div>

                        <div class="field-group">
                            <label for="limit">Limit (credit limit)</label>
                            <input type="number" step="any" id="limit" name="limit" value="{{ vals.limit }}" required>
                        </div>

                        <div class="field-group">
                            <label for="rating">Rating (credit rating)</label>
                            <input type="number" step="any" id="rating" name="rating" value="{{ vals.rating }}" required>
                        </div>

                        <div class="field-group">
                            <label for="cards">Cards (number of cards)</label>
                            <input type="number" step="any" id="cards" name="cards" value="{{ vals.cards }}" required>
                        </div>

                        <div class="field-group">
                            <label for="age">Age (years)</label>
                            <input type="number" step="any" id="age" name="age" value="{{ vals.age }}" required>
                        </div>

                        <div class="field-group">
                            <label for="education">Education (years of education)</label>
                            <input type="number" step="any" id="education" name="education" value="{{ vals.education }}" required>
                        </div>

                        <div class="field-group">
                            <label for="gender">Gender</label>
                            <select id="gender" name="gender">
                                <option value="0" {% if vals.gender == '0' %}selected{% endif %}>Male</option>
                                <option value="1" {% if vals.gender == '1' %}selected{% endif %}>Female</option>
                            </select>
                        </div>

                        <div class="field-group">
                            <label for="student">Student</label>
                            <select id="student" name="student">
                                <option value="0" {% if vals.student == '0' %}selected{% endif %}>No</option>
                                <option value="1" {% if vals.student == '1' %}selected{% endif %}>Yes</option>
                            </select>
                        </div>

                        <div class="field-group">
                            <label for="married">Married</label>
                            <select id="married" name="married">
                                <option value="0" {% if vals.married == '0' %}selected{% endif %}>No</option>
                                <option value="1" {% if vals.married == '1' %}selected{% endif %}>Yes</option>
                            </select>
                        </div>

                        <div class="field-group">
                            <label for="ethnicity">Ethnicity</label>
                            <select id="ethnicity" name="ethnicity">
                                <option value="0" {% if vals.ethnicity == '0' %}selected{% endif %}>Caucasian</option>
                                <option value="1" {% if vals.ethnicity == '1' %}selected{% endif %}>Asian</option>
                                <option value="2" {% if vals.ethnicity == '2' %}selected{% endif %}>African American</option>
                            </select>
                        </div>
                    </div>

                    <div class="csv-row">
                        <label for="csvInput">Or paste all values (select fields use numeric codes), comma separated:</label>
                        <div class="csv-controls">
                            <input type="text" id="csvInput" placeholder="e.g. 45, 4700, 350, 3, 55, 13, 1, 0, 1, 0">
                            <button type="button" class="btn-apply" onclick="applyCsv()">Fill</button>
                        </div>
                    </div>

                    <button type="submit" class="btn-predict">Predict Balance</button>

                    {% if error %}
                    <div class="error-msg">{{ error }}</div>
                    {% endif %}
                </div>

                <!-- Right Card: Prediction & Network Diagram -->
                <div class="card prediction-panel">
                    <div>
                        <div class="card-title">Prediction</div>
                        <div class="result-display">
                            <div class="result-label">PREDICTED BALANCE</div>
                            <div class="result-value">{{ prediction if prediction is not none else "—" }}</div>
                            <div class="result-sub">{{ "PREDICTION READY" if prediction is not none else "AWAITING INPUT" }}</div>
                        </div>
                    </div>

                    <div class="nn-visual" aria-hidden="true">
                        <svg viewBox="0 0 340 210" xmlns="http://www.w3.org/2000/svg">
                            <!-- Connections -->
                            <g stroke="#2a2a2a" stroke-width="1">
                                <!-- Layer 1 (10 nodes) to Layer 2 (8 nodes) -->
                                {% for i in range(10) %}
                                    {% set y1 = 15 + i * 19 %}
                                    {% for j in range(8) %}
                                        {% set y2 = 25 + j * 22 %}
                                        <line x1="40" y1="{{ y1 }}" x2="115" y2="{{ y2 }}" />
                                    {% endfor %}
                                {% endfor %}
                                <!-- Layer 2 to Layer 3 -->
                                {% for i in range(8) %}
                                    {% set y1 = 25 + i * 22 %}
                                    {% for j in range(8) %}
                                        {% set y2 = 25 + j * 22 %}
                                        <line x1="115" y1="{{ y1 }}" x2="190" y2="{{ y2 }}" />
                                    {% endfor %}
                                {% endfor %}
                                <!-- Layer 3 to Layer 4 -->
                                {% for i in range(8) %}
                                    {% set y1 = 25 + i * 22 %}
                                    {% for j in range(8) %}
                                        {% set y2 = 25 + j * 22 %}
                                        <line x1="190" y1="{{ y1 }}" x2="265" y2="{{ y2 }}" />
                                    {% endfor %}
                                {% endfor %}
                                <!-- Layer 4 to Output (1 node) -->
                                {% for i in range(8) %}
                                    {% set y1 = 25 + i * 22 %}
                                    <line x1="265" y1="{{ y1 }}" x2="315" y2="105" />
                                {% endfor %}
                            </g>

                            <!-- Layer 1 Nodes -->
                            {% for i in range(10) %}
                            <circle cx="40" cy="{{ 15 + i * 19 }}" r="4.5" fill="#111111" stroke="#a3a3a3" stroke-width="1.5" />
                            {% endfor %}

                            <!-- Layer 2 Nodes -->
                            {% for j in range(8) %}
                            <circle cx="115" cy="{{ 25 + j * 22 }}" r="4.5" fill="#111111" stroke="#a3a3a3" stroke-width="1.5" />
                            {% endfor %}

                            <!-- Layer 3 Nodes -->
                            {% for j in range(8) %}
                            <circle cx="190" cy="{{ 25 + j * 22 }}" r="4.5" fill="#111111" stroke="#a3a3a3" stroke-width="1.5" />
                            {% endfor %}

                            <!-- Layer 4 Nodes -->
                            {% for j in range(8) %}
                            <circle cx="265" cy="{{ 25 + j * 22 }}" r="4.5" fill="#111111" stroke="#a3a3a3" stroke-width="1.5" />
                            {% endfor %}

                            <!-- Output Node -->
                            <circle cx="315" cy="105" r="6" fill="#ffffff" stroke="#ffffff" stroke-width="1.5" />
                        </svg>
                    </div>
                </div>
            </div>
        </form>
    </div>

    <script>
        const fieldIds = [
            "income", "limit", "rating", "cards", "age",
            "education", "gender", "student", "married", "ethnicity"
        ];

        function applyCsv() {
            const raw = document.getElementById("csvInput").value.trim();
            if (!raw) return;
            const parts = raw.split(",").map(s => s.trim());
            if (parts.length !== fieldIds.length) {
                alert(`Please enter exactly ${fieldIds.length} comma-separated values.`);
                return;
            }
            fieldIds.forEach((id, index) => {
                const el = document.getElementById(id);
                if (el) el.value = parts[index];
            });
        }
    </script>
</body>
</html>
"""

DEFAULT_VALUES = {
    "income": "45",
    "limit": "4700",
    "rating": "350",
    "cards": "3",
    "age": "55",
    "education": "13",
    "gender": "1",
    "student": "0",
    "married": "1",
    "ethnicity": "0",
}

FIELD_ORDER = [
    "income", "limit", "rating", "cards", "age",
    "education", "gender", "student", "married", "ethnicity"
]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    vals = DEFAULT_VALUES.copy()

    if request.method == "POST":
        try:
            for key in FIELD_ORDER:
                vals[key] = request.form.get(key, "").strip()

            features = np.array(
                [[float(vals[key]) for key in FIELD_ORDER]],
                dtype=np.float32
            )
            raw_pred = model.predict(features, verbose=0)
            prediction = f"{float(raw_pred[0][0]):.2f}"
        except Exception as e:
            error = f"Prediction error: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        vals=vals,
        prediction=prediction,
        error=error
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
