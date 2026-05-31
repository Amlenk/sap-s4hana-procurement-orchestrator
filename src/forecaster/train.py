import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from model import DemandQuantileForecaster, PinballLoss

class TimeSeriesWindowDataset(Dataset):
    """
    Dataset to yield sliding windows of length 90 (input history) 
    and length 30 (future target horizon) across multiple industrial materials.
    """
    def __init__(self, x_data, y_data):
        self.x = torch.tensor(x_data, dtype=torch.float32)
        self.y = torch.tensor(y_data, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def build_sliding_windows(df, seq_len=90, horizon=30):
    """
    Constructs historical inputs and future targets for each material.
    Ensures zero leakages between sequences.
    """
    x_list = []
    y_list = []
    
    # Scale inputs globally per material to maintain internal distribution
    scalers = {}
    material_codes = df["MaterialCode"].unique()
    
    for mat in material_codes:
        mat_df = df[df["MaterialCode"] == mat].sort_values("Date").copy()
        
        # Calculate Rolling features (to give neural network clear momentum cues)
        mat_df["RollMean_7"] = mat_df["QuantitySold"].rolling(window=7, min_periods=1).mean()
        mat_df["RollStd_7"] = mat_df["QuantitySold"].rolling(window=7, min_periods=1).std().fillna(0)
        mat_df["RollMean_30"] = mat_df["QuantitySold"].rolling(window=30, min_periods=1).mean()
        
        # Create cyclical features for calendar cues (crucial for seasonality)
        day_rad = mat_df["DayOfWeek"] * (2 * np.pi / 7)
        mat_df["Day_Sin"] = np.sin(day_rad)
        mat_df["Day_Cos"] = np.cos(day_rad)
        
        month_rad = mat_df["Month"] * (2 * np.pi / 12)
        mat_df["Month_Sin"] = np.sin(month_rad)
        mat_df["Month_Cos"] = np.cos(month_rad)
        
        # Define feature columns
        feature_cols = [
            "QuantitySold", "RollMean_7", "RollStd_7", "RollMean_30",
            "Day_Sin", "Day_Cos", "Month_Sin", "Month_Cos", "UnitPrice"
        ]
        
        # Fit scaler on history
        scaler = StandardScaler()
        # Scale only numerical columns
        scale_cols = ["QuantitySold", "RollMean_7", "RollStd_7", "RollMean_30", "UnitPrice"]
        mat_df[scale_cols] = scaler.fit_transform(mat_df[scale_cols])
        scalers[mat] = scaler
        
        # Construct windows
        features = mat_df[feature_cols].values
        targets = mat_df["QuantitySold"].values # This is scaled target
        
        n_records = len(mat_df)
        for i in range(n_records - seq_len - horizon + 1):
            window_x = features[i : i + seq_len]
            window_y = targets[i + seq_len : i + seq_len + horizon]
            
            x_list.append(window_x)
            y_list.append(window_y)
            
    return np.array(x_list), np.array(y_list), scalers

def main():
    print("Loading sales history...")
    df = pd.read_csv("data/sales_history.csv")
    
    # Chronological Split: Save last 120 days for validation
    df["Date"] = pd.to_datetime(df["Date"])
    max_date = df["Date"].max()
    split_date = max_date - timedelta(days=120)
    
    train_df = df[df["Date"] <= split_date].copy()
    val_df = df[df["Date"] > split_date].copy()
    
    print(f"Training range: {train_df['Date'].min()} to {train_df['Date'].max()}")
    print(f"Validation range: {val_df['Date'].min()} to {val_df['Date'].max()}")
    
    # Build Sliding Windows
    x_train, y_train, train_scalers = build_sliding_windows(train_df)
    x_val, y_val, val_scalers = build_sliding_windows(val_df)
    
    print(f"Train Dataset Shapes: X={x_train.shape}, Y={y_train.shape}")
    print(f"Val Dataset Shapes: X={x_val.shape}, Y={y_val.shape}")
    
    # Initialize PyTorch DataLoaders
    train_dataset = TimeSeriesWindowDataset(x_train, y_train)
    val_dataset = TimeSeriesWindowDataset(x_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    
    # Initialize Model & Optimizer
    # input_dim=9 (9 features: Qty, Roll7_M, Roll7_S, Roll30_M, Day_Sin, Day_Cos, Month_Sin, Month_Cos, Price)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    model = DemandQuantileForecaster(input_dim=9, hidden_dim=64, horizon=30).to(device)
    criterion = PinballLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    epochs = 15
    best_val_loss = float("inf")
    
    print("Beginning model training loops...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            # Predict
            preds = model(batch_x, teacher_forcing_target=batch_y)
            # Compute loss
            loss = criterion(preds, batch_y)
            loss.backward()
            
            # Clip gradients to prevent explosion (Standard Master's best practice)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss = train_loss / len(train_loader.dataset)
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                
        val_loss = val_loss / len(val_loader.dataset)
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Train Pinball Loss: {train_loss:.4f} | Val Pinball Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save checkpoint
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "scalers": train_scalers,
                "input_dim": 9,
                "hidden_dim": 64,
                "horizon": 30,
                "quantiles": [0.1, 0.5, 0.9]
            }
            torch.save(checkpoint, "models/forecaster.pt")
            print(f" => Saved best model checkpoint (Val Loss: {best_val_loss:.4f})")
            
    print("\n--- Training Complete! ---")
    print(f"Best Validation Pinball Loss: {best_val_loss:.4f}")
    print("Model weights and scaler metadata successfully written to models/forecaster.pt")

if __name__ == "__main__":
    from datetime import timedelta
    main()
