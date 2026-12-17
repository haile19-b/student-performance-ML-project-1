import os
import sys
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv

from src.components.data_transformation import DataTransformation
load_dotenv()
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    train_data_path: str = os.getenv("TRAIN_DATA_PATH")
    test_data_path: str = os.getenv("TEST_DATA_PATH")
    raw_data_path: str = os.getenv("RAW_DATA_PATH")
    
    def __post_init__(self):
        if not all([
            self.train_data_path,
            self.test_data_path,
            self.raw_data_path
        ]):
            raise ValueError("Data paths are missing from the .env file")

class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()
        
    def initiate_data_ingestion(self):
        logging.info("Entered the Data Ingestion Method")
        try:
            df = pd.read_csv("notebook/data/stud.csv")
            logging.info("Read the dataset as datafream")
            
            logging.info("Creating Directories for the pathes")
            
            for path in [
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
                self.ingestion_config.raw_data_path
            ]:
                os.makedirs(os.path.dirname(path),exist_ok=True)
                
            df.to_csv(self.ingestion_config.raw_data_path,index=False,header=True)
            
            logging.info("Data split to Train/Test initiated")
            
            train_set,test_set = train_test_split(df,train_size=0.8,random_state=29)
            
            train_set.to_csv(self.ingestion_config.train_data_path,index=False,header=True)
            test_set.to_csv(self.ingestion_config.test_data_path,index=False,header=True)
            
            logging.info("Ingestion of the Data is completed")
            
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
            
        except Exception as e:
            raise CustomException(e,sys)
        
if __name__ == "__main__":
    obj = DataIngestion()
    train_data_path, test_data_path = obj.initiate_data_ingestion()
    
    data_transform_obj = DataTransformation()
    data_transform_obj.initiate_data_transformation(train_data_path,test_data_path)