#!/usr/bin/env python3
"""
Train Track Allocation Model - Main Training Script

This script trains a neural network model to predict optimal track allocations
for trains based on their characteristics and operational constraints.

Usage:
    python train_model.py --data_path your_data.csv --epochs 100 --batch_size 32
"""

import argparse
import os
import sys
import json
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional

# Import our custom modules
from data_preprocessing import TrainDataPreprocessor, load_and_preprocess_data
from track_constraints import TrackAllocationConstraints, SchedulingOptimizer
from model_architecture import TrackAllocationModel, create_and_compile_model, ModelEvaluator
from custom_loss_functions import create_loss_functions_for_model, AdaptiveLossFunction

# Set random seeds for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

class TrainingConfig:
    """Configuration class for training parameters"""
    
    def __init__(self):
        # Model parameters
        self.epochs = 100
        self.batch_size = 32
        self.learning_rate = 0.001
        self.validation_split = 0.1
        self.test_split = 0.2
        
        # Loss function type
        self.loss_type = "simplified_custom"  # "simple", "simplified_custom", "adaptive", "advanced"
        
        # Training callbacks
        self.early_stopping_patience = 15
        self.reduce_lr_patience = 8
        self.reduce_lr_factor = 0.5
        
        # Paths
        self.model_save_path = "./models"
        self.logs_path = "./logs"
        self.results_path = "./results"
        
        # Evaluation
        self.evaluate_during_training = True
        self.save_training_plots = True


class TrainingManager:
    """Manages the complete training pipeline"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.constraints = TrackAllocationConstraints()
        self.preprocessor = None
        self.model = None
        self.training_history = None
        
        # Create directories
        os.makedirs(config.model_save_path, exist_ok=True)
        os.makedirs(config.logs_path, exist_ok=True)
        os.makedirs(config.results_path, exist_ok=True)
    
    def load_and_prepare_data(self, data_path: Optional[str] = None, 
                            sample_data: Optional[pd.DataFrame] = None) -> Dict:
        """Load and preprocess training data"""
        
        print("Loading and preprocessing data...")
        
        if data_path and os.path.exists(data_path):
            print(f"Loading data from: {data_path}")
            data = load_and_preprocess_data(file_path=data_path)
        elif sample_data is not None:
            print("Using provided sample data")
            data = load_and_preprocess_data(sample_data=sample_data)
        else:
            print("Using generated sample data for demonstration")
            data = load_and_preprocess_data()
        
        self.preprocessor = data['preprocessor']
        
        print(f"Data loaded successfully!")
        print(f"Training samples: {data['X_train'].shape[0]}")
        print(f"Validation samples: {data['X_val'].shape[0]}")
        print(f"Test samples: {data['X_test'].shape[0]}")
        print(f"Feature dimensions: {data['feature_shape']}")
        print(f"Target outputs: {list(data['targets_train'].keys())}")
        
        return data
    
    def create_and_compile_model(self, feature_shape: int) -> TrackAllocationModel:
        """Create and compile the model"""
        
        print("Creating model architecture...")
        
        # Create model
        self.model = TrackAllocationModel(feature_shape, self.constraints)
        self.model.build_model()
        
        # Get loss functions based on configuration
        loss_functions = create_loss_functions_for_model(
            self.constraints, 
            loss_type=self.config.loss_type
        )
        
        # Extract adaptive loss object if present
        self.adaptive_loss_obj = loss_functions.pop('_adaptive_loss_obj', None)
        loss_functions.pop('_advanced_loss_obj', None)  # Remove if present
        
        # Compile model with appropriate loss functions
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.config.learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        # Loss weights (prioritize main line assignments)
        loss_weights = {
            'main_in': 1.5,
            'main_out': 1.0,
            'loop': 0.8
        }
        
        # Metrics
        metrics = {
            'main_in': ['accuracy', 'top_k_categorical_accuracy'],
            'main_out': ['accuracy', 'top_k_categorical_accuracy'],
            'loop': ['accuracy', 'top_k_categorical_accuracy']
        }
        
        self.model.model.compile(
            optimizer=optimizer,
            loss=loss_functions,
            loss_weights=loss_weights,
            metrics=metrics
        )
        
        print("Model compiled successfully!")
        print(self.model.get_model_summary())
        
        return self.model
    
    def create_callbacks(self) -> List:
        """Create training callbacks"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_checkpoint_path = os.path.join(
            self.config.model_save_path, 
            f"track_allocation_model_{timestamp}.h5"
        )
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=self.config.reduce_lr_factor,
                patience=self.config.reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=model_checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=os.path.join(self.config.logs_path, f"run_{timestamp}"),
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch'
            )
        ]
        
        # Add custom callback for adaptive loss updates
        if self.adaptive_loss_obj is not None:
            callbacks.append(AdaptiveLossCallback(self.adaptive_loss_obj))
        
        return callbacks
    
    def train_model(self, data: Dict) -> tf.keras.callbacks.History:
        """Train the model"""
        
        print("Starting model training...")
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Train model
        history = self.model.model.fit(
            data['X_train'],
            data['targets_train'],
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            validation_data=(data['X_val'], data['targets_val']),
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_history = history
        
        print("Training completed!")
        return history
    
    def evaluate_model(self, data: Dict) -> Dict:
        """Evaluate model performance"""
        
        print("Evaluating model performance...")
        
        # Create evaluator
        evaluator = ModelEvaluator(self.model, self.constraints)
        
        # Comprehensive evaluation
        test_data = {
            'X_test': data['X_test'],
            'targets_test': data['targets_test']
        }
        
        results = evaluator.comprehensive_evaluation(test_data)
        
        # Additional metrics
        test_loss, *test_metrics = self.model.model.evaluate(
            data['X_test'], 
            data['targets_test'], 
            verbose=0
        )
        
        results['test_loss'] = test_loss
        results['test_metrics'] = test_metrics
        
        # Print results
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Overall Allocation Efficiency: {results['allocation_efficiency']:.4f}")
        print(f"Constraint Violations: {results['constraint_violations']:.4f}")
        print(f"Test Loss: {results['test_loss']:.4f}")
        
        for track_type, accuracy in results['individual_track_accuracy'].items():
            print(f"{track_type.title()} Track Accuracy: {accuracy:.4f}")
        
        return results
    
    def save_results(self, results: Dict, timestamp: str = None):
        """Save training and evaluation results"""
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save results as JSON
        results_file = os.path.join(self.config.results_path, f"results_{timestamp}.json")
        
        # Convert numpy types to Python types for JSON serialization
        json_results = {}
        for key, value in results.items():
            if isinstance(value, (np.integer, np.floating)):
                json_results[key] = float(value)
            elif isinstance(value, dict):
                json_results[key] = {k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
                                   for k, v in value.items()}
            else:
                json_results[key] = value
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to: {results_file}")
    
    def plot_training_history(self, timestamp: str = None):
        """Plot training history"""
        
        if self.training_history is None:
            print("No training history available")
            return
        
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot loss
        axes[0, 0].plot(self.training_history.history['loss'], label='Training Loss', color='blue')
        axes[0, 0].plot(self.training_history.history['val_loss'], label='Validation Loss', color='red')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot main_out accuracy
        if 'main_out_accuracy' in self.training_history.history:
            axes[0, 1].plot(self.training_history.history['main_out_accuracy'], label='Training Acc', color='blue')
            axes[0, 1].plot(self.training_history.history['val_main_out_accuracy'], label='Validation Acc', color='red')
            axes[0, 1].set_title('Main Out Track Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot loop accuracy
        if 'loop_accuracy' in self.training_history.history:
            axes[1, 0].plot(self.training_history.history['loop_accuracy'], label='Training Acc', color='blue')
            axes[1, 0].plot(self.training_history.history['val_loop_accuracy'], label='Validation Acc', color='red')
            axes[1, 0].set_title('Loop Track Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot learning rate if available
        if hasattr(self.model.model.optimizer, 'learning_rate'):
            lr_values = [self.model.model.optimizer.learning_rate.numpy()] * len(self.training_history.history['loss'])
            axes[1, 1].plot(lr_values, label='Learning Rate', color='green')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.config.results_path, f"training_history_{timestamp}.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Training plots saved to: {plot_file}")
    
    def run_complete_pipeline(self, data_path: Optional[str] = None,
                            sample_data: Optional[pd.DataFrame] = None) -> Dict:
        """Run the complete training pipeline"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Starting training pipeline at {timestamp}")
        
        try:
            # 1. Load and prepare data
            data = self.load_and_prepare_data(data_path, sample_data)
            
            # 2. Create and compile model
            self.create_and_compile_model(data['feature_shape'])
            
            # 3. Train model
            history = self.train_model(data)
            
            # 4. Evaluate model
            results = self.evaluate_model(data)
            
            # 5. Save results
            self.save_results(results, timestamp)
            
            # 6. Plot training history
            if self.config.save_training_plots:
                self.plot_training_history(timestamp)
            
            print(f"\nTraining pipeline completed successfully!")
            print(f"Results saved with timestamp: {timestamp}")
            
            return results
            
        except Exception as e:
            print(f"Error during training pipeline: {str(e)}")
            raise


class AdaptiveLossCallback(tf.keras.callbacks.Callback):
    """Custom callback for updating adaptive loss weights"""
    
    def __init__(self, adaptive_loss_obj: AdaptiveLossFunction):
        super().__init__()
        self.adaptive_loss_obj = adaptive_loss_obj
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None and epoch > 0:  # Skip first epoch
            current_losses = {
                'classification': logs.get('loss', 0.0),
                'constraint': 0.0,  # Placeholder
                'throughput': 0.0,  # Placeholder  
                'delay': 0.0,       # Placeholder
                'priority': 0.0     # Placeholder
            }
            
            self.adaptive_loss_obj.update_weights(current_losses)
            
            if epoch % 10 == 0:  # Print weights every 10 epochs
                weights = self.adaptive_loss_obj.weights.numpy()
                print(f"\nEpoch {epoch} - Adaptive weights: {weights}")


def create_sample_data(n_samples: int = 5000) -> pd.DataFrame:
    """Create sample training data for demonstration"""
    
    np.random.seed(42)
    
    # Generate realistic train data
    train_types = ['express', 'passenger', 'goods', 'freight', 'local']
    type_weights = [0.15, 0.4, 0.2, 0.15, 0.1]  # Realistic distribution
    
    data = {
        'train_id': range(n_samples),
        'arrival_time': pd.date_range('2024-01-01', periods=n_samples, freq='5T'),
        'train_type': np.random.choice(train_types, n_samples, p=type_weights),
        'priority': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'dwell_time_min': np.random.gamma(2, 5).clip(3, 30)[:n_samples],  # Realistic dwell times
        'length_km': np.random.normal(400, 150).clip(100, 800)[:n_samples],
        'speed_kmph': np.random.normal(85, 25).clip(40, 160)[:n_samples],
        'headway_buffer_min': np.random.exponential(3).clip(1, 15)[:n_samples],
    }
    
    df = pd.DataFrame(data)
    
    # Create realistic track assignments based on train type
    def assign_tracks(row):
        if row['train_type'] in ['express', 'passenger']:
            main_in = np.random.choice(4)
            main_out = np.random.choice(12) if np.random.rand() > 0.3 else np.nan
            loop = np.random.choice(12) if np.random.rand() > 0.5 else np.nan
        elif row['train_type'] == 'local':
            main_in = np.random.choice(4)
            main_out = np.nan  # Local trains don't use main out
            loop = np.random.choice(12) if np.random.rand() > 0.3 else np.nan
        else:  # goods, freight
            main_in = np.random.choice(4)
            main_out = np.nan  # Goods trains don't use platforms
            loop = np.random.choice(2) + 12 if np.random.rand() > 0.4 else np.nan  # Use goods tracks
        
        return pd.Series([main_in, main_out, loop])
    
    df[['main_line_IN', 'main_line_OUT', 'loop_line']] = df.apply(assign_tracks, axis=1)
    
    return df


def main():
    """Main function for command line interface"""
    
    parser = argparse.ArgumentParser(description='Train Track Allocation Model')
    parser.add_argument('--data_path', type=str, help='Path to training data CSV file')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--loss_type', type=str, default='simplified_custom', 
                       choices=['simple', 'simplified_custom', 'adaptive', 'advanced'],
                       help='Type of loss function to use')
    parser.add_argument('--sample_size', type=int, default=5000, 
                       help='Size of sample data if no data_path provided')
    
    args = parser.parse_args()
    
    # Create configuration
    config = TrainingConfig()
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.learning_rate = args.learning_rate
    config.loss_type = args.loss_type
    
    # Create training manager
    trainer = TrainingManager(config)
    
    # Prepare data
    if args.data_path:
        print(f"Using data from: {args.data_path}")
        sample_data = None
    else:
        print(f"Creating sample data with {args.sample_size} samples")
        sample_data = create_sample_data(args.sample_size)
        args.data_path = None
    
    # Run training pipeline
    results = trainer.run_complete_pipeline(
        data_path=args.data_path,
        sample_data=sample_data
    )
    
    print("\nTraining completed successfully!")
    return results


if __name__ == "__main__":
    main()