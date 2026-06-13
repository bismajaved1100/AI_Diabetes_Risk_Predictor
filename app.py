from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import sqlite3

app = Flask(__name__)

# 1. Load the "Brain"
model = joblib.load('diabetes_model.pkl')

# Get the feature names the model expects
# (Important so the input matches the training format)
FEATURE_NAMES = [
    'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker', 'Stroke', 
    'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies', 
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth', 
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
]

@app.route('/')
def home():
    return render_template('index.html')

def map_age_to_category(age):
    if age < 25: return 1
    elif age < 30: return 2
    elif age < 35: return 3
    elif age < 40: return 4
    elif age < 45: return 5
    elif age < 50: return 6
    elif age < 55: return 7
    elif age < 60: return 8
    elif age < 65: return 9
    elif age < 70: return 10
    elif age < 75: return 11
    elif age < 80: return 12
    else: return 13
    
# Function to initialize the database
def init_db():
    conn = sqlite3.connect('patients.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            cnic TEXT,
            BMI REAL, 
            Age REAL, 
            HighBP INTEGER, 
            HighChol INTEGER, 
            Smoker INTEGER, 
            Stroke INTEGER, 
            HeartDisease INTEGER, 
            PhysActivity INTEGER, 
            GenHlth INTEGER, 
            Prediction INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Capture Identity (For DB only)
    name = request.form.get('patient_name')
    cnic = request.form.get('cnic')

    # 2. Capture and Map Vitals (For AI and DB)
    raw_age = float(request.form.get('Age', 0))
    age_category = map_age_to_category(raw_age)
    
    # We only put medical features in the dictionary for the AI
    data_dict = {x: float(request.form.get(x, 0)) for x in FEATURE_NAMES}
    data_dict['Age'] = age_category 
    
    # AI only gets the vitals (Names/CNICs are ignored by input_df)
    input_df = pd.DataFrame([list(data_dict.values())], columns=FEATURE_NAMES)
    
    prediction = int(model.predict(input_df)[0])
    probability = model.predict_proba(input_df)[0][1] * 100
    
    # 3. Save EVERYTHING to Database
    try:
        conn = sqlite3.connect('patients.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO patients (
                patient_name, cnic, BMI, Age, HighBP, HighChol, 
                Smoker, Stroke, HeartDisease, PhysActivity, GenHlth, Prediction
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            name, cnic, data_dict['BMI'], raw_age, data_dict['HighBP'], 
            data_dict['HighChol'], data_dict['Smoker'], data_dict['Stroke'], 
            data_dict['HeartDiseaseorAttack'], data_dict['PhysActivity'], 
            data_dict['GenHlth'], prediction
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error: {e}")

    result = "High Risk" if prediction == 1 else "Low Risk"
    return render_template('index.html', 
                           prediction_text=f'Patient: {name} | Result: {result}',
                           risk_score=f'Probability: {probability:.2f}%')
    

@app.route('/retrain')
def retrain():
    # 1. Load data from SQLite
    conn = sqlite3.connect('patients.db')
    new_data = pd.read_sql_query("SELECT * FROM patients", conn)
    conn.close()
    
    if len(new_data) < 10: # Wait until you have at least 10 new cases
        return "Not enough new data to retrain yet."

    # 2. Re-train logic (simplified)
    # In a real project, you'd append new_data to your original CSV data
    X_new = new_data.drop(['id', 'Prediction'], axis=1)
    y_new = new_data['Prediction']
    
    model.fit(X_new, y_new) # Fine-tuning
    joblib.dump(model, 'diabetes_model.pkl')
    
    return "Model successfully updated with new patient cases!"

if __name__ == "__main__":
    app.run(debug=True)