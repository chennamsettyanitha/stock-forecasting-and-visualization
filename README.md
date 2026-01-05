This project is a machine-learning–based stock forecasting system that predicts future stock prices using historical closing prices.

It consists of three connected components:

LSTM Model (Deep Learning)

Learns patterns from past stock closing prices

Predicts future prices based on the last 60 days

Flask API (Backend Service)

Exposes the trained LSTM model as a REST API

Accepts recent stock prices and returns predictions

Streamlit Dashboard (Frontend)

Fetches live stock data

<img width="600" height="398" alt="_- visual selection (2)" src="https://github.com/user-attachments/assets/3bdb2221-9879-4211-853c-ca71f1b10075" />


Technologies Used

 Programming & ML

Python

TensorFlow / Keras (LSTM)

NumPy

Pandas

Scikit-learn (MinMaxScaler)

 Backend

Flask

REST API

Joblib (Model & Scaler storage)

 Frontend

Streamlit

Plotly (Interactive charts)

 Financial Analysis

TA-Lib / ta (Technical Indicators)

 External API

Alpha Vantage API (Live stock data)

 Tools

Visual Studio Code

Virtual Environment (venv)
