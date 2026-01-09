import joblib
import numpy as np
import pandas as pd
import os
import logging

class VolatilityPredictor:
    def __init__(self, model_dir='models', history_path=None):
        self.model_path = os.path.join(model_dir, 'crypto_vol_model.pkl')
        self.scaler_path = os.path.join(model_dir, 'scaler.pkl')
        self.history_path = history_path
        self.model = None
        self.scaler = None
        self.history_df = None
        # Define the exact feature order used during training
        self.feature_names = [
            'open', 'high', 'low', 'close', 'volume', 'marketCap', 
            'log_ret', 'vol_7d', 'sma_20', 'upper_bb', 'lower_bb', 'atr', 'liq_ratio'
        ]
        self._load_artifacts()
        self._load_history()

    def _load_artifacts(self):
        """Loads the trained model and scaler."""
        try:
            if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
                raise FileNotFoundError("Model or Scaler not found in 'models/' directory.")
            
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            logging.info("Artifacts loaded successfully.")
        except Exception as e:
            logging.error(f"Error loading artifacts: {e}")
            raise

    def _load_history(self):
        """Loads historical raw data if a history path is provided."""
        if not self.history_path:
            return
        try:
            if not os.path.exists(self.history_path):
                raise FileNotFoundError(f"History data not found at {self.history_path}")
            df = pd.read_csv(self.history_path)
            if 'Unnamed: 0' in df.columns:
                df = df.drop(columns=['Unnamed: 0'])
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            self.history_df = df
            logging.info("History data loaded successfully.")
        except Exception as e:
            logging.error(f"Error loading history data: {e}")
            self.history_df = None

    def list_crypto_names(self):
        if self.history_df is None:
            return []
        return sorted(self.history_df['crypto_name'].dropna().unique().tolist())

    def _compute_indicators(self, df):
        df = df.copy()
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
        df['vol_7d'] = df['log_ret'].rolling(window=7).std()

        df['sma_20'] = df['close'].rolling(20).mean()
        df['std_20'] = df['close'].rolling(20).std()
        df['upper_bb'] = df['sma_20'] + (2 * df['std_20'])
        df['lower_bb'] = df['sma_20'] - (2 * df['std_20'])

        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift()).abs()
        tr3 = (df['low'] - df['close'].shift()).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df['atr'] = tr.rolling(14).mean()

        df['liq_ratio'] = df['volume'] / df['marketCap'].replace(0, np.nan)
        return df

    def prepare_features_from_raw(self, raw_input, crypto_name, history_window=60):
        """
        Builds the engineered feature row using historical data for a crypto.
        """
        if self.history_df is None:
            raise ValueError("History data not loaded. Provide history_path when initializing.")

        df_hist = self.history_df[self.history_df['crypto_name'] == crypto_name].copy()
        if df_hist.empty:
            raise ValueError(f"No history found for crypto: {crypto_name}")

        df_hist = df_hist.sort_values('date').tail(history_window)
        if len(df_hist) < 20:
            raise ValueError("Insufficient history to compute rolling indicators (need >= 20 rows).")

        new_row = {
            'open': raw_input.get('open', np.nan),
            'high': raw_input.get('high', np.nan),
            'low': raw_input.get('low', np.nan),
            'close': raw_input.get('close', np.nan),
            'volume': raw_input.get('volume', np.nan),
            'marketCap': raw_input.get('marketCap', np.nan),
            'crypto_name': crypto_name,
            'date': pd.Timestamp.utcnow().normalize(),
        }

        df_all = pd.concat([df_hist, pd.DataFrame([new_row])], ignore_index=True)
        df_all = self._compute_indicators(df_all)

        feature_row = df_all.iloc[-1]
        features = feature_row[self.feature_names].to_dict()
        if pd.isnull(pd.Series(features)).any():
            raise ValueError("Computed features contain NaN values. Check inputs and history length.")
        return features

    def _predict_from_features(self, features_dict):
        missing = [f for f in self.feature_names if f not in features_dict]
        if missing:
            raise ValueError(f"Missing required features: {', '.join(missing)}")

        # 2. Convert to DataFrame BEFORE scaling to match scaler expectations
        # (Optional but good practice if scaler was fit with feature names)
        df_raw = pd.DataFrame([[features_dict[f] for f in self.feature_names]],
                              columns=self.feature_names)

        # 3. Scale the features
        # Note: transform() returns a numpy array, stripping column names!
        scaled_array = self.scaler.transform(df_raw)
            
        # 4. RECONSTRUCT DataFrame with column names for the Model
        # This is the specific fix for the UserWarning
        df_scaled = pd.DataFrame(scaled_array, columns=self.feature_names)
            
        # 5. Predict
        prediction = self.model.predict(df_scaled)
        return prediction[0]

    def predict(self, input_data):
        """
        Accepts a full feature dictionary, scales, and predicts.
        """
        try:
            return self._predict_from_features(input_data)
        except Exception as e:
            logging.error(f"Prediction failed: {e}")
            return None

    def predict_from_raw(self, raw_input, crypto_name, history_window=60):
        """
        Accepts raw OHLCV + MarketCap, engineers features, then predicts.
        """
        try:
            features = self.prepare_features_from_raw(raw_input, crypto_name, history_window)
            return self._predict_from_features(features)
            
        except Exception as e:
            logging.error(f"Prediction failed: {e}")
            return None

# Simple test block
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    predictor = VolatilityPredictor(history_path=os.path.join('data', 'dataset.csv'))
    
    test_input = {
        'open': 19500,
        'high': 20500,
        'low': 19000,
        'close': 20000,
        'volume': 1000000000,
        'marketCap': 10000000000,
    }
    
    result = predictor.predict_from_raw(test_input, crypto_name="Bitcoin")
    print(f"Test Prediction (Target Volatility): {result}")
