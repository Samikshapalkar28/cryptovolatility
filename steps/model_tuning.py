import optuna
import pandas as pd
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from typing import Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ModelTuner:
    """
    Class responsible for Hyperparameter Tuning using Optuna.
    """
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.X_train = None
        self.y_train = None
        self._load_and_split_data()

    def _load_and_split_data(self):
        """
        Loads data from path and prepares X_train/y_train for tuning.
        """
        try:
            df = pd.read_csv(self.data_path)
            
            # Define Features (Must match training features)
            features = ['open', 'high', 'low', 'close', 'volume', 'marketCap', 
                        'log_ret', 'vol_7d', 'sma_20', 'upper_bb', 'lower_bb', 'atr', 'liq_ratio']
            target = 'target_vol'
            
            X = df[features]
            y = df[target]

            # Time-Series Split (80/20) - Tuning only on Train set
            split_idx = int(len(df) * 0.8)
            self.X_train = X.iloc[:split_idx]
            self.y_train = y.iloc[:split_idx]
            
        except Exception as e:
            logging.error(f"Error loading data for tuning: {e}")
            raise e

    def objective(self, trial: optuna.trial.Trial) -> float:
        """
        Objective function for Random Forest Regressor.
        """
        # 1. Define Search Space
        n_estimators = trial.suggest_int('n_estimators', 50, 300)
        max_depth = trial.suggest_int('max_depth', 3, 20)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 15)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 8)
        
        # 2. Define Model (Regressor)
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )

        # 3. Cross-Validation (Maximize negative MSE)
        # We use neg_mean_squared_error because Optuna maximizes by default. 
        # Higher (closer to 0) is better.
        scores = cross_val_score(model, self.X_train, self.y_train, n_jobs=-1, cv=3, scoring='neg_mean_squared_error')
        return scores.mean()

    def tune(self, n_trials: int = 20) -> Dict[str, Any]:
        logging.info("Starting Optuna Hyperparameter Tuning...")
        study = optuna.create_study(direction="maximize") # Maximize negative MSE (minimize error)
        
        try:
            study.optimize(self.objective, n_trials=n_trials)
            logging.info(f"Best params: {study.best_params}")
            return study.best_params
        except Exception as e:
            logging.error(f"Error during tuning: {e}")
            raise e