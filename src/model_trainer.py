# src/model_trainer.py - Model training module

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import logging
from typing import Dict, List, Tuple, Optional
import warnings

from config import SystemConfig, ModelConfig, FilePaths, FEATURE_COLUMNS
from utils import preprocess_train_data, prepare_training_data, calculate_model_performance_metrics

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrainTrackAllocationTrainer:
    """Advanced trainer for train track allocation model"""
    
    def __init__(self):
        self.system_config = SystemConfig()
        self.model_config = ModelConfig()
        self.model = None
        self.scaler = StandardScaler()
        self.train_type_encoder = None
        self.history = None
        
    def create_advanced_model(self, input_dim: int) -> Model:
        """Create advanced multi-output neural network architecture"""
        
        logger.info("Creating advanced neural network architecture...")
        
        # Input layer
        inputs = Input(shape=(input_dim,), name='input_features')
        
        # Shared feature extraction layers
        shared = Dense(256, activation='relu', name='shared_dense_1')(inputs)
        shared = BatchNormalization(name='shared_bn_1')(shared)
        shared = Dropout(self.model_config.DROPOUT_RATE, name='shared_dropout_1')(shared)
        
        shared = Dense(128, activation='relu', name='shared_dense_2')(shared)
        shared = BatchNormalization(name='shared_bn_2')(shared)
        shared = Dropout(0.25, name='shared_dropout_2')(shared)
        
        shared = Dense(64, activation='relu', name='shared_dense_3')(shared)
        shared = Dropout(0.2, name='shared_dropout_3')(shared)
        
        # Specialized branches for each track type
        
        # Mainline IN branch (4 tracks)
        mainline_in_branch = Dense(32, activation='relu', name='mainline_in_dense_1')(shared)
        mainline_in_branch = Dropout(0.15, name='mainline_in_dropout')(mainline_in_branch)
        mainline_in_output = Dense(
            self.system_config.MAINLINE_IN_TRACKS,
            activation='softmax',
            name='mainline_in'
        )(mainline_in_branch)
        
        # Loop line branch (14 tracks - most complex)
        loop_branch = Dense(64, activation='relu', name='loop_dense_1')(shared)
        loop_branch = Dropout(0.2, name='loop_dropout_1')(loop_branch)
        loop_branch = Dense(32, activation='relu', name='loop_dense_2')(loop_branch)
        loop_branch = Dropout(0.15, name='loop_dropout_2')(loop_branch)
        loop_output = Dense(
            self.system_config.TOTAL_LOOP_TRACKS,
            activation='softmax',
            name='loop_line'
        )(loop_branch)
        
        # Mainline OUT branch (12 tracks)
        mainline_out_branch = Dense(48, activation='relu', name='mainline_out_dense_1')(shared)
        mainline_out_branch = Dropout(0.15, name='mainline_out_dropout')(mainline_out_branch)
        mainline_out_output = Dense(
            self.system_config.MAINLINE_OUT_TRACKS,
            activation='softmax',
            name='mainline_out'
        )(mainline_out_branch)
        
        # Create the complete model
        model = Model(
            inputs=inputs,
            outputs=[mainline_in_output, loop_output, mainline_out_output],
            name='TrainTrackAllocationModel'
        )
        
        # Compile with custom loss weights for throughput optimization
        model.compile(
            optimizer=Adam(
                learning_rate=self.model_config.LEARNING_RATE,
                beta_1=0.9,
                beta_2=0.999
            ),
            loss={
                'mainline_in': 'sparse_categorical_crossentropy',
                'loop_line': 'sparse_categorical_crossentropy',
                'mainline_out': 'sparse_categorical_crossentropy'
            },
            loss_weights=self.model_config.LOSS_WEIGHTS,
            metrics=['accuracy']
        )
        
        logger.info("Model architecture created successfully")
        return model
    
    def prepare_data_for_training(self, df: pd.DataFrame) -> Tuple:
        """Prepare and split data for training"""
        
        logger.info("Preparing data for training...")
        
        # Preprocess data
        df_processed, self.train_type_encoder = preprocess_train_data(df, fit_encoder=True)
        
        # Prepare training data
        X, y_main_in, y_loop, y_main_out = prepare_training_data(df_processed)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data with stratification
        X_train, X_test, y_main_in_train, y_main_in_test = train_test_split(
            X_scaled, y_main_in,
            test_size=self.model_config.TEST_SIZE,
            random_state=self.model_config.RANDOM_STATE,
            stratify=y_main_in
        )
        
        _, _, y_loop_train, y_loop_test = train_test_split(
            X_scaled, y_loop,
            test_size=self.model_config.TEST_SIZE,
            random_state=self.model_config.RANDOM_STATE,
            stratify=y_loop
        )
        
        _, _, y_main_out_train, y_main_out_test = train_test_split(
            X_scaled, y_main_out,
            test_size=self.model_config.TEST_SIZE,
            random_state=self.model_config.RANDOM_STATE,
            stratify=y_main_out
        )
        
        logger.info(f"Data prepared - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        
        return (X_train, X_test, y_main_in_train, y_main_in_test, 
                y_loop_train, y_loop_test, y_main_out_train, y_main_out_test)
    
    def train_model(self, df: pd.DataFrame) -> Dict:
        """Train the complete model"""
        
        logger.info("Starting model training process...")
        
        # Prepare data
        (X_train, X_test, y_main_in_train, y_main_in_test, 
         y_loop_train, y_loop_test, y_main_out_train, y_main_out_test) = self.prepare_data_for_training(df)
        
        # Create model
        self.model = self.create_advanced_model(X_train.shape[1])
        
        # Display model summary
        logger.info("Model Architecture:")
        self.model.summary()
        
        # Define callbacks for optimized training
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.model_config.EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.model_config.REDUCE_LR_PATIENCE,
                min_lr=0.0001,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=str(FilePaths.MODEL_FILE),
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train the model
        logger.info("Starting model training...")
        self.history = self.model.fit(
            X_train,
            {
                'mainline_in': y_main_in_train,
                'loop_line': y_loop_train,
                'mainline_out': y_main_out_train
            },
            validation_split=self.model_config.VALIDATION_SPLIT,
            epochs=self.model_config.EPOCHS,
            batch_size=self.model_config.BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate model
        logger.info("Evaluating model performance...")
        evaluation_results = self.evaluate_model(
            X_test, y_main_in_test, y_loop_test, y_main_out_test
        )
        
        # Save model and preprocessors
        self.save_model_and_preprocessors()
        
        logger.info("Model training completed successfully!")
        
        return {
            'training_history': self.history.history,
            'evaluation_results': evaluation_results,
            'model_summary': self.get_model_summary()
        }
    
    def evaluate_model(self, X_test: np.ndarray, y_main_in_test: np.ndarray, 
                      y_loop_test: np.ndarray, y_main_out_test: np.ndarray) -> Dict:
        """Comprehensive model evaluation"""
        
        logger.info("Performing comprehensive model evaluation...")
        
        # Make predictions
        predictions = self.model.predict(X_test, verbose=0)
        
        # Get predicted classes
        pred_main_in = np.argmax(predictions[0], axis=1)
        pred_loop = np.argmax(predictions[1], axis=1)
        pred_main_out = np.argmax(predictions[2], axis=1)
        
        # Calculate performance metrics for each track type
        metrics = {}
        
        # Mainline IN metrics
        metrics['mainline_in'] = calculate_model_performance_metrics(
            y_main_in_test, pred_main_in, 'mainline_in'
        )
        
        # Loop line metrics
        metrics['loop_line'] = calculate_model_performance_metrics(
            y_loop_test, pred_loop, 'loop_line'
        )
        
        # Mainline OUT metrics
        metrics['mainline_out'] = calculate_model_performance_metrics(
            y_main_out_test, pred_main_out, 'mainline_out'
        )
        
        # Overall metrics
        overall_accuracy = (
            metrics['mainline_in']['accuracy'] + 
            metrics['loop_line']['accuracy'] + 
            metrics['mainline_out']['accuracy']
        ) / 3
        
        # Confidence analysis
        confidence_scores = {
            'mainline_in': np.mean(np.max(predictions[0], axis=1)),
            'loop_line': np.mean(np.max(predictions[1], axis=1)),
            'mainline_out': np.mean(np.max(predictions[2], axis=1))
        }
        
        evaluation_results = {
            'individual_metrics': metrics,
            'overall_accuracy': overall_accuracy,
            'confidence_scores': confidence_scores,
            'model_performance_grade': self.get_performance_grade(overall_accuracy)
        }
        
        self.print_evaluation_results(evaluation_results)
        
        return evaluation_results
    
    def get_performance_grade(self, accuracy: float) -> str:
        """Get performance grade based on accuracy"""
        if accuracy >= 0.95:
            return 'Excellent (A+)'
        elif accuracy >= 0.90:
            return 'Very Good (A)'
        elif accuracy >= 0.85:
            return 'Good (B+)'
        elif accuracy >= 0.80:
            return 'Satisfactory (B)'
        elif accuracy >= 0.75:
            return 'Needs Improvement (C)'
        else:
            return 'Poor (D)'
    
    def print_evaluation_results(self, results: Dict):
        """Print formatted evaluation results"""
        
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        
        print(f"Overall Performance Grade: {results['model_performance_grade']}")
        print(f"Overall Accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
        
        print(f"\nIndividual Track Type Performance:")
        for track_type, metrics in results['individual_metrics'].items():
            print(f"\n{track_type.replace('_', ' ').title()}:")
            print(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
            print(f"  Utilization Balance: {metrics['utilization_balance']:.4f}")
        
        print(f"\nAverage Prediction Confidence:")
        for track_type, confidence in results['confidence_scores'].items():
            print(f"  {track_type.replace('_', ' ').title()}: {confidence:.4f}")
        
        print("\n" + "="*60)
    
    def save_model_and_preprocessors(self):
        """Save trained model and all preprocessors"""
        
        logger.info("Saving model and preprocessors...")
        
        # Save model
        self.model.save(FilePaths.MODEL_FILE)
        
        # Save preprocessors
        joblib.dump(self.scaler, FilePaths.SCALER_FILE)
        joblib.dump(self.train_type_encoder, FilePaths.ENCODER_FILE)
        joblib.dump(FEATURE_COLUMNS, FilePaths.FEATURE_NAMES_FILE)
        
        logger.info("Model and preprocessors saved successfully!")
        logger.info(f"Files saved:")
        logger.info(f"  Model: {FilePaths.MODEL_FILE}")
        logger.info(f"  Scaler: {FilePaths.SCALER_FILE}")
        logger.info(f"  Encoder: {FilePaths.ENCODER_FILE}")
        logger.info(f"  Features: {FilePaths.FEATURE_NAMES_FILE}")
    
    def plot_training_history(self, save_plot: bool = True):
        """Plot training history with comprehensive metrics"""
        
        if self.history is None:
            logger.warning("No training history available to plot")
            return
        
        logger.info("Creating training history plots...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Loss plot
        axes[0, 0].plot(self.history.history['loss'], label='Training Loss', linewidth=2)
        axes[0, 0].plot(self.history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plots for each track type
        track_types = ['mainline_in', 'loop_line', 'mainline_out']
        positions = [(0, 1), (0, 2), (1, 0)]
        
        for track_type, (row, col) in zip(track_types, positions):
            train_key = f'{track_type}_accuracy'
            val_key = f'val_{track_type}_accuracy'
            
            if train_key in self.history.history and val_key in self.history.history:
                axes[row, col].plot(self.history.history[train_key], 
                                  label='Training', linewidth=2)
                axes[row, col].plot(self.history.history[val_key], 
                                  label='Validation', linewidth=2)
                axes[row, col].set_title(f'{track_type.replace("_", " ").title()} Accuracy', 
                                       fontsize=14, fontweight='bold')
                axes[row, col].set_xlabel('Epoch')
                axes[row, col].set_ylabel('Accuracy')
                axes[row, col].legend()
                axes[row, col].grid(True, alpha=0.3)
        
        # Learning rate plot (if available)
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], color='red', linewidth=2)
            axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        
        # Training summary
        axes[1, 2].axis('off')
        summary_text = f"""
        Training Summary:
        
        Total Epochs: {len(self.history.history['loss'])}
        Final Training Loss: {self.history.history['loss'][-1]:.4f}
        Final Validation Loss: {self.history.history['val_loss'][-1]:.4f}
        
        Best Validation Loss: {min(self.history.history['val_loss']):.4f}
        
        Model Status: Training Completed
        """
        axes[1, 2].text(0.1, 0.5, summary_text, fontsize=12, 
                       verticalalignment='center', fontfamily='monospace')
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = FilePaths.LOGS_DIR / "training_history.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to: {plot_path}")
        
        plt.show()
    
    def get_model_summary(self) -> Dict:
        """Get comprehensive model summary"""
        
        if self.model is None:
            return {"error": "No model available"}
        
        return {
            'total_parameters': self.model.count_params(),
            'trainable_parameters': sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]),
            'model_layers': len(self.model.layers),
            'input_shape': self.model.input_shape,
            'output_shapes': [output.shape for output in self.model.outputs],
            'optimizer': self.model.optimizer.get_config(),
            'loss_functions': list(self.model.loss.keys()) if hasattr(self.model.loss, 'keys') else str(self.model.loss)
        }

def main():
    """Main training function for standalone execution"""
    
    logger.info("Starting train track allocation model training...")
    
    # Initialize trainer
    trainer = TrainTrackAllocationTrainer()
    
    # Load or generate data (for testing, we'll generate)
    from data_generator import TrainDataGenerator
    
    generator = TrainDataGenerator()
    df = generator.generate_realistic_dataset(15000)  # Smaller dataset for testing
    
    # Train model
    training_results = trainer.train_model(df)
    
    # Plot training history
    trainer.plot_training_history()
    
    logger.info("Training completed successfully!")
    return trainer, training_results

if __name__ == "__main__":
    trained_model, results = main()