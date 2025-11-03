from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
import pandas as pd
import numpy as np
import os
import pickle
from datetime import datetime as dt
import torch
import plotly.graph_objects as go
from plotly.offline import plot
from utils.data_processor import preprocess_data, extract_features, normalize_data
from models.regression_models import train_linear_regression, train_svr, train_random_forest
from models.lstm_model import train_lstm, LSTMModel, prepare_lstm_data

app = Flask(__name__)
app.secret_key = 'stock_prediction_secret_key_v0'

UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs('models/saved', exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER


# -------------------- Routes --------------------
@app.route('/')
def index():
    return render_template('index.html', now=dt.utcnow())


@app.route('/analysis')
def analysis():
    return render_template('analysis.html', now=dt.utcnow())


@app.route('/about')
def about():
    return render_template('about.html', now=dt.utcnow())


# -------------------- Upload Route --------------------
@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    initial_data = session.get('last_input_data', {})  # Load previous data

    if request.method == 'POST':
        try:
            ticker_symbol = request.form.get('ticker_symbol', 'AAPL')
            company_name = request.form.get('company_name', 'Apple Inc.')
            exchange = request.form.get('exchange', 'NASDAQ')

            ma_50 = request.form.get('ma_50')
            rsi = request.form.get('rsi')
            upper_band = request.form.get('upper_band')
            lower_band = request.form.get('lower_band')
            macd = request.form.get('macd')
            market_cap = request.form.get('market_cap')
            pe_ratio = request.form.get('pe_ratio')
            eps = request.form.get('eps')
            dividend_yield = request.form.get('dividend_yield')

            dates = request.form.getlist('date[]')
            opens = request.form.getlist('open[]')
            highs = request.form.getlist('high[]')
            lows = request.form.getlist('low[]')
            closes = request.form.getlist('close[]')
            volumes = request.form.getlist('volume[]')

            data_rows = []
            for i in range(len(dates)):
                if all([dates[i], opens[i], highs[i], lows[i], closes[i], volumes[i]]):
                    data_rows.append({
                        'Date': dates[i],
                        'Open': float(opens[i]),
                        'High': float(highs[i]),
                        'Low': float(lows[i]),
                        'Close': float(closes[i]),
                        'Volume': int(volumes[i])
                    })

            if not data_rows:
                flash("No valid rows found.")
                return render_template('upload.html', now=dt.utcnow(), initial_data=initial_data)

            df = pd.DataFrame(data_rows)
            session_id = dt.now().strftime("%Y%m%d%H%M%S")
            processed_csv = os.path.join(app.config['UPLOAD_FOLDER'], f'processed_{session_id}.csv')
            df.to_csv(processed_csv, index=False)

            # Save form and table data
            session['last_input_data'] = {
                'ticker_symbol': ticker_symbol,
                'company_name': company_name,
                'exchange': exchange,
                'ma_50': ma_50,
                'rsi': rsi,
                'upper_band': upper_band,
                'lower_band': lower_band,
                'macd': macd,
                'market_cap': market_cap,
                'pe_ratio': pe_ratio,
                'eps': eps,
                'dividend_yield': dividend_yield,
                'date[]': dates,
                'open[]': opens,
                'high[]': highs,
                'low[]': lows,
                'close[]': closes,
                'volume[]': volumes
            }

            session[f'stock_info_{session_id}'] = {
    'ticker_symbol': ticker_symbol,
    'company_name': company_name,
    'exchange': exchange,
    'ma_50': ma_50 or 'N/A',
    'rsi': rsi or 'N/A',
    'upper_band': upper_band or 'N/A',
    'lower_band': lower_band or 'N/A',
    'macd': macd or 'N/A',
    'market_cap': market_cap or 'N/A',
    'pe_ratio': pe_ratio or 'N/A',
    'eps': eps or 'N/A',
    'dividend_yield': dividend_yield or 'N/A',
    'row_count': len(df)
}


            flash('Stock data submitted and processed successfully!')
            return redirect(url_for('select_model', session_id=session_id))

        except Exception as e:
            flash(f"Error processing upload: {str(e)}")
            return render_template('upload.html', now=dt.utcnow(), initial_data=initial_data)

    return render_template('upload.html', now=dt.utcnow(), initial_data=initial_data)



# -------------------- Model Selection --------------------
@app.route('/select_model/<session_id>', methods=['GET', 'POST'])
def select_model(session_id):
    stock_info = session.get(f'stock_info_{session_id}', {})
    processed_file = os.path.join(app.config['UPLOAD_FOLDER'], f'processed_{session_id}.csv')

    if not stock_info or not os.path.exists(processed_file):
        flash('Session expired or data not found.')
        return redirect(url_for('upload_file'))

    if request.method == 'POST':
        selected_models = request.form.getlist('models')
        if not selected_models:
            flash('Please select at least one model')
            return redirect(request.url)

        try:
            df = pd.read_csv(processed_file)
            df_processed = preprocess_data(df.copy())
            X, y = extract_features(df_processed)

            if X.shape[0] == 0:
                flash("No valid features found for prediction.")
                return redirect(request.url)

            X_normalized = normalize_data(X)

            split_idx = max(1, int(len(X_normalized) * 0.8))
            X_train = X_normalized[:split_idx]
            X_test = X_normalized[split_idx:] if split_idx < len(X_normalized) else X_normalized[-1:]
            y_train = y[:split_idx]
            y_test = y[split_idx:] if split_idx < len(y) else np.array([y[-1]])

            results = {}
            for model_name in selected_models:
                try:
                    if X_train.shape[0] < 2:
                        predictions = np.array([y[-1]] * len(y_test))
                        accuracy = 100.0
                    else:
                        if model_name == 'linear_regression':
                            model, predictions, accuracy = train_linear_regression(X_train, y_train, X_test, y_test)
                        elif model_name == 'svr':
                            model, predictions, accuracy = train_svr(X_train, y_train, X_test, y_test)
                        elif model_name == 'random_forest':
                            model, predictions, accuracy = train_random_forest(X_train, y_train, X_test, y_test)
                        elif model_name == 'lstm':
                            model, predictions, accuracy = train_lstm(X_train, y_train, X_test, y_test)

                    predictions = np.array(predictions).flatten()
                    results[model_name] = {
                        'accuracy': float(accuracy),
                        'last_predicted_prices': predictions[-5:].tolist() if len(predictions) >= 5 else predictions.tolist()
                    }
                except Exception as e:
                    flash(f"Error training {model_name}: {str(e)}")

            session[f'prediction_results_{session_id}'] = results
            return redirect(url_for('candlestick_view', session_id=session_id))

        except Exception as e:
            flash(f"Error during training: {str(e)}")
            return redirect(request.url)

    return render_template('select_model.html', session_id=session_id, stock_info=stock_info, now=dt.utcnow())


# -------------------- Candlestick View --------------------
@app.route('/candlestick/<session_id>')
def candlestick_view(session_id):
    stock_info = session.get(f'stock_info_{session_id}', {})
    results = session.get(f'prediction_results_{session_id}', {})
    processed_file = os.path.join(app.config['UPLOAD_FOLDER'], f'processed_{session_id}.csv')

    if not os.path.exists(processed_file) or not results:
        flash("No data or predictions found.")
        return redirect(url_for('select_model', session_id=session_id))

    df = pd.read_csv(processed_file)
    fig = go.Figure(data=[go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        increasing_line_color='green',
        decreasing_line_color='red'
    )])

    for model_name, model_data in results.items():
        predicted = model_data['last_predicted_prices']
        predicted = predicted[-min(len(predicted), len(df)):]
        fig.add_trace(go.Scatter(
            x=df['Date'].tail(len(predicted)),
            y=predicted,
            mode='lines+markers',
            name=f'{model_name} Prediction'
        ))

    fig.update_layout(
        title=f"Candlestick Chart with Predictions",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white"
    )

    candle_div = plot(fig, output_type='div')
    return render_template('candlestick.html', candle_div=candle_div, stock_info=stock_info, now=dt.utcnow())


# -------------------- API --------------------
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json
    if not data or 'stock_data' not in data or 'model' not in data:
        return jsonify({'error': 'Invalid request data'}), 400

    try:
        df = pd.DataFrame(data['stock_data'])
        df = preprocess_data(df)
        X, _ = extract_features(df)
        X = X if X.shape[0] > 0 else np.array([[0] * df.shape[1]])
        X_normalized = normalize_data(X)
        model_name = data['model']

        if model_name == 'lstm':
            model_path = 'models/saved/lstm_pytorch.pt'
            if not os.path.exists(model_path):
                return jsonify({'error': 'LSTM model not found. Please train it first.'}), 404

            model = LSTMModel(X_normalized.shape[1], 50, 2, 1)
            model.load_state_dict(torch.load(model_path))
            model.eval()

            X_lstm_input, _ = prepare_lstm_data(X_normalized, np.zeros(len(X_normalized)), 10)
            if len(X_lstm_input) == 0:
                return jsonify({'error': 'Not enough data for LSTM prediction.'}), 400
            X_tensor = torch.FloatTensor(X_lstm_input)

            with torch.no_grad():
                prediction = model(X_tensor).numpy().flatten()
        else:
            model_path = f'models/saved/{model_name}.pkl'
            if not os.path.exists(model_path):
                return jsonify({'error': f'Model {model_name} not found. Please train it first.'}), 404
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            prediction = model.predict(X_normalized)

        return jsonify({'prediction': prediction.tolist(), 'model': model_name})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)
