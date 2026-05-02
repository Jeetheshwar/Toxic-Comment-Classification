import sys
import pandas as pd
import logging
import great_expectations as gx

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def validate_data():
    try:
        # Load dataset
        csv_url = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        logger.info(f"Loading data from {csv_url}")
        df = pd.read_csv(csv_url, sep=";")
        
        # Initialize Great Expectations Context (demonstration of integration)
        try:
            context = gx.get_context()
            logger.info(f"Great Expectations Context initialized: {context}")
        except Exception as e:
            logger.warning(f"Could not initialize GE Context: {e}")

        logger.info("Starting validation (using Pandas checks)...")
        
        # Check 1: 'fixed acidity' should not be null
        if df["fixed acidity"].isnull().any():
            logger.error("Validation failed: 'fixed acidity' contains null values.")
            sys.exit(1)
        else:
            logger.info("Validation passed: 'fixed acidity' has no null values.")

        # Check 2: 'quality' should be between 3 and 9
        # Get values outside range
        invalid_quality = df[~df["quality"].between(3, 9)]
        if not invalid_quality.empty:
            logger.error(f"Validation failed: 'quality' values fall outside range [3, 9]. Count: {len(invalid_quality)}")
            sys.exit(1)
        else:
             logger.info("Validation passed: 'quality' is valid (between 3 and 9).")

        logger.info("All data validations passed successfully.")
        
    except Exception as e:
        logger.error(f"An error occurred during validation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    validate_data()
