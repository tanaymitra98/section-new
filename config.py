# config.py - Configuration file for train scheduling system

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# System Configuration
class SystemConfig:
    # Track Configuration
    MAINLINE_IN_TRACKS = 4
    MAINLINE_OUT_TRACKS = 12
    LOOP_PASSENGER_TRACKS = 12  # Platforms 1-12 for passenger/express
    LOOP_GOODS_TRACKS = 2       # Platforms 13-14 for goods
    TOTAL_LOOP_TRACKS = 14
    
    # Train Priority System (1 = highest priority)
    TRAIN_PRIORITIES = {
        'EXPRESS': 1,
        'PASSENGER': 2,
        'GOODS': 3,
        'FREIGHT': 4,
        'MAINTENANCE': 5
    }
    
    # Train type distribution for data generation
    TRAIN_TYPE_DISTRIBUTION = {
        'EXPRESS': 0.15,
        'PASSENGER': 0.50,
        'GOODS': 0.25,
        'FREIGHT': 0.08,
        'MAINTENANCE': 0.02
    }

# Model Configuration
class ModelConfig:
    # Data generation
    N_SAMPLES = 25000
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Neural network parameters
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.001
    DROPOUT_RATE = 0.3
    
    # Training parameters
    VALIDATION_SPLIT = 0.2
    EARLY_STOPPING_PATIENCE = 10
    REDUCE_LR_PATIENCE = 5
    
    # Loss weights for multi-output optimization
    LOSS_WEIGHTS = {
        'mainline_in': 1.0,
        'loop_line': 2.0,      # Higher weight for platform allocation
        'mainline_out': 1.2
    }

# File paths
class FilePaths:
    # Model files
    MODEL_FILE = MODELS_DIR / "train_track_allocation_model.h5"
    SCALER_FILE = MODELS_DIR / "train_scaler.pkl"
    ENCODER_FILE = MODELS_DIR / "train_type_encoder.pkl"
    FEATURE_NAMES_FILE = MODELS_DIR / "feature_names.pkl"
    
    # Data files
    RAW_DATASET = RAW_DATA_DIR / "train_data.csv"
    PROCESSED_DATASET = PROCESSED_DATA_DIR / "processed_train_data.csv"
    
    # Log files
    TRAINING_LOG = LOGS_DIR / "training.log"
    PREDICTION_LOG = LOGS_DIR / "predictions.log"

# Feature configuration
FEATURE_COLUMNS = [
    'arrival_time', 'train_type_encoded', 'priority', 'dwell_time_min',
    'length_km', 'speed_kmph', 'headway_buffer_min', 'hour_of_day',
    'minute_of_hour', 'is_morning_peak', 'is_evening_peak', 'is_peak_hour',
    'is_daytime', 'total_occupancy_time', 'speed_efficiency',
    'length_efficiency', 'priority_weight', 'congestion_risk', 'throughput_score'
]

# Logging configuration
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'DEBUG',
            'formatter': 'standard',
            'class': 'logging.FileHandler',
            'filename': str(TRAINING_LOG),
            'mode': 'a',
        },
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'DEBUG',
            'propagate': False
        }
    }
}