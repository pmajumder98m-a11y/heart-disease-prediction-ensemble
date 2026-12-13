from flask import Flask, render_template, request
import numpy as np
import pickle
import csv
import os

app = Flask(__name__)

# 1. Load the pickled models when the server starts
with open('ensemble_models.pkl', 'rb') as f:
    models = pickle.load(f)

rf_model = models['rf']
gb_model = models['gb']
lr_model = models['lr']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_and_store', methods=['POST'])
def predict_and_store():
    if request.method == 'POST':
        # 2. Gather form data
        features = [
            float(request.form['age']), float(request.form['sex']), float(request.form['cp']),
            float(request.form['trestbps']), float(request.form['chol']), float(request.form['fbs']),
            float(request.form['restecg']), float(request.form['thalachh']), float(request.form['exang']),
            float(request.form['oldpeak']), float(request.form['slope']), float(request.form['ca']),
            float(request.form['thal'])
        ]
        
        # 3. Save data to CSV
        storage_file = 'collected_patient_data.csv'
        file_exists = os.path.isfile(storage_file)
        with open(storage_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalachh', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
            writer.writerow(features)

        # 4. Generate Probabilities for Class 1 (Heart Disease)
        features_array = np.array([features])
        
        rf_prob = rf_model.predict_proba(features_array)[0][1]
        gb_prob = gb_model.predict_proba(features_array)[0][1]
        lr_prob = lr_model.predict_proba(features_array)[0][1]
        
        # 5. Apply Ensemble Logic and Threshold
        avg_prob = (rf_prob + gb_prob + lr_prob) / 3.0
        prediction_threshold = 0.64
        
        final_class = 1 if avg_prob >= prediction_threshold else 0
        
        # 6. Package results for the HTML page
        results = {
            'rf_prob': rf_prob,
            'gb_prob': gb_prob,
            'lr_prob': lr_prob,
            'avg_prob': avg_prob,
            'threshold': prediction_threshold,
            'final_class': final_class
        }
            
        return render_template('index.html', results=results)

if __name__ == "__main__":
    app.run(debug=True)