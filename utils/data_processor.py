import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def preprocess_data(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df.sort_values('Date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def extract_features(df):
    X = df[['Open', 'High', 'Low', 'Close', 'Volume']].values
    y = df['Close'].values
    return X, y

def normalize_data(X):
    scaler = MinMaxScaler()
    return scaler.fit_transform(X)
