import pandas as pd
import numpy as np
import joblib
import os
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - TRAINING - %(message)s')

def train_model(data_path, model_save_path, params=None):
    """
    Trains the Random Forest model. 
    If params are provided, uses them. Otherwise, uses defaults.
    """
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Processed data not found at {data_path}")
        
        df = pd.read_csv(data_path)
        
        # Features & Target
        features = ['open', 'high', 'low', 'close', 'volume', 'marketCap', 
                    'log_ret', 'vol_7d', 'sma_20', 'upper_bb', 'lower_bb', 'atr', 'liq_ratio']
        target = 'target_vol'
        
        X = df[features]
        y = df[target]

        # Time-Series Split (80/20)
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Initialize Model (Default or Optimized)
        if params:
            logging.info(f"Training with optimized parameters: {params}")
            rf = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        else:
            logging.info("Training with DEFAULT parameters...")
            rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)

        rf.fit(X_train, y_train)
        
        # Evaluation
        preds = rf.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        metrics = {"RMSE": rmse, "MAE": mae, "R2": r2}
        
        # Save Model
        joblib.dump(rf, model_save_path)
        logging.info(f"Model saved to {model_save_path}")
        
        return metrics
        
    except Exception as e:
        logging.error(f"Training failed: {e}")
        raise