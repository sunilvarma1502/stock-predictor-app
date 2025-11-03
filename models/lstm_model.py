import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import r2_score
import os

class LSTMModel(nn.Module):
  def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
      super(LSTMModel, self).__init__()
      self.hidden_dim = hidden_dim
      self.num_layers = num_layers
      
      self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.2)
      self.fc = nn.Linear(hidden_dim, output_dim)
      
  def forward(self, x):
      h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
      c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
      
      out, _ = self.lstm(x, (h0, c0))
      out = self.fc(out[:, -1, :])
      return out

def prepare_lstm_data(X, y, time_steps=10):
  """
  Prepare data for LSTM model
  
  Args:
      X: Feature matrix
      y: Target variable
      time_steps: Number of time steps for LSTM
  
  Returns:
      X_lstm: Reshaped feature matrix for LSTM
      y_lstm: Target variable
  """
  X_lstm, y_lstm = [], []
  
  for i in range(len(X) - time_steps):
      X_lstm.append(X[i:i + time_steps])
      y_lstm.append(y[i + time_steps])
  
  return np.array(X_lstm), np.array(y_lstm)

def train_lstm(X_train, y_train, X_test, y_test, time_steps=10, epochs=50, batch_size=32):
  """
  Train an LSTM model using PyTorch
  
  Args:
      X_train: Training features
      y_train: Training target
      X_test: Testing features
      y_test: Testing target
      time_steps: Number of time steps for LSTM
      epochs: Number of training epochs
      batch_size: Batch size for training
  
  Returns:
      model: Trained model
      predictions: Predictions on test data
      accuracy: R^2 score
  """
  # Prepare data for LSTM
  X_train_lstm, y_train_lstm = prepare_lstm_data(X_train, y_train, time_steps)
  X_test_lstm, y_test_lstm = prepare_lstm_data(X_test, y_test, time_steps)
  
  # Ensure there's enough data after preparing for LSTM
  if len(X_train_lstm) == 0 or len(X_test_lstm) == 0:
      raise ValueError("Not enough data to prepare for LSTM training/testing with given time_steps.")

  # Convert to PyTorch tensors
  X_train_tensor = torch.FloatTensor(X_train_lstm)
  y_train_tensor = torch.FloatTensor(y_train_lstm).view(-1, 1)
  X_test_tensor = torch.FloatTensor(X_test_lstm)
  
  # Define model parameters
  input_dim = X_train_lstm.shape[2]
  hidden_dim = 50
  num_layers = 2
  output_dim = 1
  
  # Initialize model
  model = LSTMModel(input_dim, hidden_dim, num_layers, output_dim)
  
  # Define loss function and optimizer
  criterion = nn.MSELoss()
  optimizer = optim.Adam(model.parameters(), lr=0.001)
  
  # Train model
  model.train()
  for epoch in range(epochs):
      # Mini-batch training
      for i in range(0, len(X_train_tensor), batch_size):
          batch_X = X_train_tensor[i:i+batch_size]
          batch_y = y_train_tensor[i:i+batch_size]
          
          # Forward pass
          outputs = model(batch_X)
          loss = criterion(outputs, batch_y)
          
          # Backward and optimize
          optimizer.zero_grad()
          loss.backward()
          optimizer.step()
      
      # Optional: print loss every few epochs
      # if (epoch+1) % 10 == 0:
      #     print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
  
  # Make predictions
  model.eval()
  with torch.no_grad():
      predictions = model(X_test_tensor).numpy().flatten()
  
  # Calculate accuracy
  accuracy = r2_score(y_test_lstm, predictions)
  
  # Save model
  save_model(model, 'lstm_pytorch')
  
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
  torch.save(model.state_dict(), f'models/saved/{model_name}.pt')
