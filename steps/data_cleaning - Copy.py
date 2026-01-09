import pandas as pd
import numpy as np
import logging

def clean_data(df):
    """
    Performs initial data cleaning: duplicates and infinite values.
    """
    try:
        logging.info("Starting data cleaning...")
        initial_shape = df.shape
        
        # 1. Remove Duplicates
        df = df.drop_duplicates(subset=['crypto_name', 'date'])
        
        # 2. Handle Infinite Values (replace with NaN then drop or fill)
        # We replace with NaN first to handle them uniformly
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        # 3. Drop rows with missing KEY metrics (Close/Volume) immediately
        # We can't interpolate these safely for financial data without bias
        df.dropna(subset=['close', 'volume', 'high', 'low'], inplace=True)
        
        logging.info(f"Cleaning complete. Rows dropped: {initial_shape[0] - df.shape[0]}")
        return df
        
    except Exception as e:
        logging.error(f"Error in data cleaning: {e}")
        raise