# config.py
# This file keeps all paths and settings in one place.

import os
from dotenv import load_dotenv

# Main project folder (one level above src)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Read the .env file
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Folders
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Data files
RAW_FILE = os.path.join(DATA_DIR, "heart.csv")
CLEAN_FILE = os.path.join(DATA_DIR, "heart_cleaned.csv")
TRAIN_FILE = os.path.join(DATA_DIR, "train.csv")
TEST_FILE = os.path.join(DATA_DIR, "test.csv")
AUGMENTED_FILE = os.path.join(DATA_DIR, "train_augmented_smote.csv")

# Model file
MODEL_FILE = os.path.join(MODEL_DIR, "random_forest_model.pkl")

# Settings from .env
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))
TEST_SIZE = float(os.getenv("TEST_SIZE", 0.2))
N_TREES = int(os.getenv("N_TREES", 200))

# Name of the column we want to predict (1 = heart disease, 0 = no heart disease)
TARGET = "output"
