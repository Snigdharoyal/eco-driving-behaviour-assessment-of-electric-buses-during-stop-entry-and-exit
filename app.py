from flask import Flask, render_template, request, redirect, url_for, session, flash
import joblib
import numpy as np
import os
import sqlite3
from hashlib import sha256

app = Flask(__name__)
app.secret_key = 'eco_drive_secret_key'

# Database Setup
def init_db():
    conn = sqlite3.connect('eco_driving.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user'
        )
    ''')
    # Add an admin if not exists
    cursor.execute("SELECT * FROM users WHERE role = 'admin'")
    if not cursor.fetchone():
        hashed_pw = sha256('admin123'.encode()).hexdigest()
        cursor.execute("INSERT INTO users (username, email, password, role) VALUES (?, ?, ?, ?)", 
                       ('admin', 'admin@ecodrive.ai', hashed_pw, 'admin'))
    conn.commit()
    conn.close()

init_db()

# Load models and results
models = {}
accuracy_results = {}
label_encoder = None

def load_resources():
    global models, accuracy_results, label_encoder
    try:
        if os.path.exists('models/randomforest_model.pkl'):
            models['RandomForest'] = joblib.load('models/randomforest_model.pkl')
            models['GradientBoosting'] = joblib.load('models/gradientboosting_model.pkl')
            models['DecisionTree'] = joblib.load('models/decisiontree_model.pkl')
            models['LightGBM'] = joblib.load('models/lightgbm_model.pkl')
            accuracy_results = joblib.load('models/accuracy_results.pkl')
            label_encoder = joblib.load('models/label_encoder.pkl')
    except Exception as e:
        print(f"Error loading models: {e}")

load_resources()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        hashed_pw = sha256(password.encode()).hexdigest()
        
        try:
            conn = sqlite3.connect('eco_driving.db')
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username, email, password, role) VALUES (?, ?, ?, ?)", 
                           (username, email, hashed_pw, 'user'))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or Email already exists.', 'error')
            
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        hashed_pw = sha256(password.encode()).hexdigest()
        
        conn = sqlite3.connect('eco_driving.db')
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, hashed_pw))
        user = cursor.fetchone()
        conn.close()
        
        if user:
            session['user_id'] = user[0]
            session['username'] = user[1]
            session['role'] = user[4]
            if user[4] == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('predict'))
        else:
            flash('Invalid credentials.', 'error')
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session or session['role'] != 'user':
        return redirect(url_for('login'))
        
    prediction = None
    selected_model = 'LightGBM'
    
    if request.method == 'POST':
        try:
            speed = float(request.form['speed'])
            stops = int(request.form['stops'])
            time = float(request.form['time'])
            selected_model = request.form['model']
            
            model = models.get(selected_model)
            if model:
                input_data = np.array([[speed, stops, time]])
                pred_encoded = model.predict(input_data)[0]
                if label_encoder:
                    prediction = label_encoder.inverse_transform([int(pred_encoded)])[0]
                else:
                    prediction = pred_encoded
        except Exception as e:
            print(f"Prediction error: {e}")
            
    return render_template('index.html', prediction=prediction, models=models.keys(), selected_model=selected_model)

@app.route('/admin_dashboard')
def admin_dashboard():
    if 'user_id' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))
        
    conn = sqlite3.connect('eco_driving.db')
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, email, role FROM users WHERE role = 'user'")
    users = cursor.fetchall()
    conn.close()
    
    return render_template('dashboard.html', metrics=accuracy_results, users=users)

if __name__ == '__main__':
    app.run(debug=True)
