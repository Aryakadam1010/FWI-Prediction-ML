import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
from flask import Flask, request, jsonify, render_template

application = Flask(__name__)
app = application

# import the models so that we can interact with it
ridge_model = pickle.load(open('models/ridge5.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler5.pkl', 'rb'))

@app.route("/")
def index():
    return render_template('index.html')


@app.route('/prediction', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'POST':
        
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Region = float(request.form.get('Region'))

        # Data without Classes variable
        data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Region]])
        scaled_data = standard_scaler.transform(data)
        prediction = ridge_model.predict(scaled_data)

        fwi_value = prediction[0]

        # Custom FWI message logic
        if fwi_value < 12:
            message = "🔥 Good & Safe: Fire risk is low."
        elif fwi_value < 30:
            message = "⚠ Manageable: Fire conditions are moderate. Stay alert!"
        else:
            message = "🚨 High Risk: Fire danger is severe. Take precautions!"

        return render_template('home.html', result=fwi_value, message=message)

    return render_template('home.html')


if __name__ == "__main__":
    app.run(debug=True, port=5000)
