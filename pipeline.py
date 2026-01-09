import logging
import os
import pandas as pd # Needed for type hinting if used, but strictly not for logic below
from steps.data_ingestion import load_data
from steps.data_cleaning import clean_data
from steps.data_preprocessing import preprocess_data
from steps.model_training import train_model
from steps.model_tuning import ModelTuner

# Setup Pipeline Logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - PIPELINE - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler()
    ],
    force=True
)

def print_showcase(metrics, title="Model Metrics"):
    print("\n" + "="*40)
    print(f"   {title}")
    print("="*40)
    for k, v in metrics.items():
        print(f"{k:<10}: {v:.5f}")
    print("="*40 + "\n")

def run_pipeline():
    logging.info("Pipeline execution started.")
    
    try:
        # --- 1. Data Ingestion ---
        df = load_data('data/dataset.csv')
        
        # --- 2. Data Cleaning ---
        df = clean_data(df)
        
        # --- 3. Preprocessing ---
        df_processed = preprocess_data(df)
        data_path = 'data/processed_crypto_data.csv'
        df_processed.to_csv(data_path, index=False)
        
        # --- 4. Initial Model Training (Default Params) ---
        logging.info("Step 4: Training Baseline Model...")
        model_path = os.path.join('models', 'crypto_vol_model.pkl')
        if not os.path.exists('models'):
            os.makedirs('models')
            
        metrics_default = train_model(data_path, model_path, params=None)
        
        # --- 5. Showcase Metrics ---
        print_showcase(metrics_default, "BASELINE MODEL PERFORMANCE")
        
        # --- 6. Model Tuning ---
        # FIX: We now pass the path, and the class handles the loading/splitting
        logging.info("Step 6: Tuning Hyperparameters...")
        tuner = ModelTuner(data_path) 
        
        best_params = tuner.tune(n_trials=20)
        
        print(f"Optimal Parameters Found: {best_params}")
        
        # --- 7. Retrain with Best Params ---
        logging.info("Step 7: Retraining with Best Parameters...")
        metrics_optimized = train_model(data_path, model_path, params=best_params)
        
        # --- Final Showcase ---
        print_showcase(metrics_optimized, "OPTIMIZED MODEL PERFORMANCE")
        
        logging.info("Pipeline finished successfully.")
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        # raise e # Optional: Raise if you want the script to crash on error

if __name__ == "__main__":
    run_pipeline()