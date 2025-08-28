from flask import Flask, render_template, request
import numpy as np
from joblib import load

app = Flask(__name__)
model = load('crop_recommendation_model.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        input_features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        proba = model.predict_proba(input_features)[0]

        # Get top 3 crops
        top_indices = np.argsort(proba)[::-1][:3]
        prediction_list = [(model.classes_[i], round(proba[i]*100, 2)) 
                           for i in top_indices if proba[i] > 0.0]

        return render_template('index.html', prediction_list=prediction_list)
    except Exception as e:
        return render_template('index.html', prediction_text=f"❌ Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
