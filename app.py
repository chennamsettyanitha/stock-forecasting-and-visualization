from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import joblib

# Load model and scaler
model = tf.keras.models.load_model('lstm_model.h5')
scaler = joblib.load('scaler.save')  # Ensure this matches training

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json['input']
        horizon = int(request.json.get('horizon', 1))

        if len(data) != 60 or len(data[0]) != 1:
            return jsonify({'error': 'Input must be 60 time steps of 1 feature (close price) each.'}), 400

        input_array = np.array(data)
        input_scaled = scaler.transform(input_array)
        sequence = input_scaled.tolist()

        forecast = []
        for _ in range(horizon):
            input_seq = np.array(sequence[-60:]).reshape(1, 60, 1)
            pred = model.predict(input_seq, verbose=0)
            forecast.append(pred[0][0])
            sequence.append([pred[0][0]])

        forecast_scaled = np.array(forecast).reshape(-1, 1)
        forecast_rescaled = scaler.inverse_transform(forecast_scaled).flatten().tolist()

        return jsonify({'forecast': forecast_rescaled})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
