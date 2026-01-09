import pandas as pd
import logging
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_data(file_path):
    """
    Loads data from CSV, converts dates, and ensures sorting.
    """
    try:
        logging.info(f"Loading data from {file_path}...")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        df = pd.read_csv(file_path)
        
        # Ensure Date Consistency
        df['date'] = pd.to_datetime(df['date'])
        
        # CRITICAL: Sort by Crypto and Date for rolling window calculations
        df = df.sort_values(['crypto_name', 'date']).reset_index(drop=True)
        
        logging.info(f"Data loaded successfully. Shape: {df.shape}")
        return df
        
    except Exception as e:
        logging.error(f"Error in data ingestion: {e}")
        raise