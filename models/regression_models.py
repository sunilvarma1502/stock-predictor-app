from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import pickle
import os

def train_linear_regression(X_train, y_train, X_test, y_test):
  """
  Train a Linear Regression model
  
  Args:
      X_train: Training features
      y_train: Training target
      X_test: Testing features
      y_test: Testing target
  
  Returns:
      model: Trained model
      predictions: Predictions on test data
      accuracy: R^2 score
  """
  # Initialize model
  model = LinearRegression()
  
  # Train model
  model.fit(X_train, y_train)
  
  # Make predictions
  predictions = model.predict(X_test)
  
  # Calculate accuracy
  accuracy = r2_score(y_test, predictions)
  
  # Save model
  save_model(model, 'linear_regression')
  
  return model, predictions, accuracy

def train_svr(X_train, y_train, X_test, y_test):
  """
  Train a Support Vector Regression model
  
  Args:
      X_train: Training features
      y_train: Training target
      X_test: Testing features
      y_test: Testing target
  
  Returns:
      model: Trained model
      predictions: Predictions on test data
      accuracy: R^2 score
  """
  # Initialize model
  model = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
  
  # Train model
  model.fit(X_train, y_train)
  
  # Make predictions
  predictions = model.predict(X_test)
  
  # Calculate accuracy
  accuracy = r2_score(y_test, predictions)
  
  # Save model
  save_model(model, 'svr')
  
  return model, predictions, accuracy

def train_random_forest(X_train, y_train, X_test, y_test):
  """
  Train a Random Forest Regression model
  
  Args:
      X_train: Training features
      y_train: Training target
      X_test: Testing features
      y_test: Testing target
  
  Returns:
      model: Trained model
      predictions: Predictions on test data
      accuracy: R^2 score
  """
  # Initialize model
  model = RandomForestRegressor(n_estimators=100, random_state=42)
  
  # Train model
  model.fit(X_train, y_train)
  
  # Make predictions
  predictions = model.predict(X_test)
  
  # Calculate accuracy
  accuracy = r2_score(y_test, predictions)
  
  # Save model
  save_model(model, 'random_forest')
  
  return model, predictions, accuracy

def save_model(model, model_name):
  """
  Save trained model to disk
  
  Args:
      model: Trained model
      model_name: Name of the model
  """
  # Create directory if it doesn't exist
  if not os.path.exists('models/saved'):
      os.makedirs('models/saved')
  
  # Save model
  with open(f'models/saved/{model_name}.pkl', 'wb') as f:
      pickle.dump(model, f)
