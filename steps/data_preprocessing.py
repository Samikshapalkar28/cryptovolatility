import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
import logging

def calculate_features(group):
    """
    Helper function to calculate features for a single crypto group.
    """
    # 1. Volatility Targets
    group['log_ret'] = np.log(group['close'] / group['close'].shift(1))
    group['vol_7d'] = group['log_ret'].rolling(window=7).std()
    group['target_vol'] = group['vol_7d'].shift(-1)  # Target: Next day's volatility
    
    # 2. Technical Indicators
    # Bollinger Bands
    group['sma_20'] = group['close'].rolling(20).mean()
    group['std_20'] = group['close'].rolling(20).std()
    group['upper_bb'] = group['sma_20'] + (2 * group['std_20'])
    group['lower_bb'] = group['sma_20'] - (2 * group['std_20'])
    
    # ATR (Average True Range)
    tr1 = group['high'] - group['low']
    tr2 = abs(group['high'] - group['close'].shift())
    tr3 = abs(group['low'] - group['close'].shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    group['atr'] = tr.rolling(14).mean()
    
    # Liquidity Ratio
    group['liq_ratio'] = group['volume'] / group['marketCap'].replace(0, np.nan)
    
    return group

def preprocess_data(df):
    """
    Orchestrates feature engineering and scaling.
    """
    try:
        logging.info("Starting Feature Engineering...")
        
        # Apply calculations per cryptocurrency
        df = df.groupby('crypto_name', group_keys=False).apply(calculate_features)
        
        # Drop NaNs created by rolling windows (first 20 rows of each coin)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        
        # Define features to scale
        features = ['open', 'high', 'low', 'close', 'volume', 'marketCap', 
                    'log_ret', 'vol_7d', 'sma_20', 'upper_bb', 'lower_bb', 
                    'atr', 'liq_ratio']
        
        logging.info("Fitting and saving scaler...")
        scaler = RobustScaler()
        df[features] = scaler.fit_transform(df[features])
        
        # Save Scaler for the App
        save_path = 'models/scaler.pkl'
        joblib.dump(scaler, save_path)
        
        logging.info(f"Scaler Saved:{save_path}")
        logging.info(f"Preprocessing complete. Final shape: {df.shape}")
        return df
        
    except Exception as e:
        logging.error(f"Error in preprocessing: {e}")
        raise