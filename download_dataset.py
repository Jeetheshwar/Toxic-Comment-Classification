import os
import kaggle
from kaggle.api.kaggle_api_extended import KaggleApi

def download_dataset():
    """
    Downloads the Toxic Comment Classification Challenge dataset using the Kaggle API.
    """
    try:
        # Initialize the Kaggle API
        api = KaggleApi()
        api.authenticate()
        
        # Download the dataset
        print("Downloading dataset...")
        api.competition_download_files('toxic-comment-classification-challenge')
        
        print("Dataset downloaded successfully!")
        print("Please check the 'toxic-comment-classification-challenge.zip' file in your current directory.")
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        print("Please make sure:")
        print("1. Your kaggle.json file is properly set up")
        print("2. You have accepted the competition rules on Kaggle")
        print("3. You have sufficient disk space")

if __name__ == "__main__":
    download_dataset() 