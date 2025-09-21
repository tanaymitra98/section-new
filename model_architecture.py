import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from track_constraints import TrackAllocationConstraints

class TrackAllocationModel:
    """
    Multi-output neural network for train track allocation prediction
    """
    
    def __init__(self, input_shape: int, constraints: TrackAllocationConstraints):
        self.input_shape = input_shape
        self.constraints = constraints
        self.model = None
        self.history = None
        
        # Output dimensions
        self.main_in_outputs = constraints.MAIN_LINE_IN_TRACKS + 1  # +1 for no assignment
        self.main_out_outputs = constraints.MAIN_LINE_OUT_TRACKS + 1
        self.loop_outputs = constraints.LOOP_LINES_TOTAL + 1
    
    def create_attention_layer(self, inputs, name: str, units: int = 64):
        """
        Create attention mechanism for feature importance
        """
        # Multi-head attention for feature importance
        attention = layers.MultiHeadAttention(
            num_heads=4, 
            key_dim=units//4,
            name=f"{name}_attention"
        )(inputs, inputs)
        
        # Add & Norm
        attention_output = layers.Add(name=f"{name}_add")([inputs, attention])
        attention_output = layers.LayerNormalization(name=f"{name}_norm")(attention_output)
        
        return attention_output
    
    def create_shared_encoder(self, inputs):
        """
        Create shared encoder layers for feature extraction
        """
        # Input normalization
        x = layers.BatchNormalization(name="input_norm")(inputs)
        
        # Dense layers with residual connections
        x1 = layers.Dense(256, activation='relu', name="shared_dense_1")(x)
        x1 = layers.Dropout(0.3, name="shared_dropout_1")(x1)
        x1 = layers.BatchNormalization(name="shared_norm_1")(x1)
        
        x2 = layers.Dense(128, activation='relu', name="shared_dense_2")(x1)
        x2 = layers.Dropout(0.2, name="shared_dropout_2")(x2)
        x2 = layers.BatchNormalization(name="shared_norm_2")(x2)
        
        # Residual connection
        if x1.shape[-1] != x2.shape[-1]:
            x1_proj = layers.Dense(128, name="residual_projection")(x1)
        else:
            x1_proj = x1
        
        x = layers.Add(name="residual_add")([x1_proj, x2])
        x = layers.Activation('relu', name="residual_activation")(x)
        
        # Feature attention using Keras layers
        x_expanded = layers.Reshape((1, -1))(x)  # Add sequence dimension for attention
        x_attention = self.create_attention_layer(x_expanded, "feature", 128)
        x = layers.Reshape((-1,))(x_attention)  # Remove sequence dimension
        
        return x
    
    def create_track_specific_head(self, shared_features, track_type: str, output_size: int):
        """
        Create track-specific prediction head
        """
        # Track-specific processing
        x = layers.Dense(64, activation='relu', name=f"{track_type}_dense_1")(shared_features)
        x = layers.Dropout(0.2, name=f"{track_type}_dropout_1")(x)
        x = layers.BatchNormalization(name=f"{track_type}_norm_1")(x)
        
        x = layers.Dense(32, activation='relu', name=f"{track_type}_dense_2")(x)
        x = layers.Dropout(0.1, name=f"{track_type}_dropout_2")(x)
        
        # Priority-aware layer
        priority_weights = layers.Dense(32, activation='sigmoid', name=f"{track_type}_priority")(x)
        x = layers.Multiply(name=f"{track_type}_priority_mul")([x, priority_weights])
        
        # Final prediction
        output = layers.Dense(output_size, activation='softmax', name=f"{track_type}")(x)
        
        return output
    
    def build_model(self):
        """
        Build the complete multi-output model
        """
        # Input layer
        inputs = layers.Input(shape=(self.input_shape,), name="train_features")
        
        # Shared encoder
        shared_features = self.create_shared_encoder(inputs)
        
        # Track-specific heads
        main_in_output = self.create_track_specific_head(
            shared_features, "main_in", self.main_in_outputs
        )
        
        main_out_output = self.create_track_specific_head(
            shared_features, "main_out", self.main_out_outputs
        )
        
        loop_output = self.create_track_specific_head(
            shared_features, "loop", self.loop_outputs
        )
        
        # Create model
        self.model = Model(
            inputs=inputs,
            outputs={
                'main_in': main_in_output,
                'main_out': main_out_output,
                'loop': loop_output
            },
            name="TrackAllocationModel"
        )
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001):
        """
        Compile the model with custom loss and metrics
        """
        if self.model is None:
            raise ValueError("Model must be built before compilation")
        
        # Custom optimizer with scheduling
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
        
        # Loss functions (will be replaced with custom loss)
        losses = {
            'main_in': 'categorical_crossentropy',
            'main_out': 'categorical_crossentropy',
            'loop': 'categorical_crossentropy'
        }
        
        # Loss weights (prioritize main line assignments)
        loss_weights = {
            'main_in': 1.5,  # Higher weight for main line in
            'main_out': 1.0,
            'loop': 0.8
        }
        
        # Metrics
        metrics = {
            'main_in': ['accuracy', 'top_k_categorical_accuracy'],
            'main_out': ['accuracy', 'top_k_categorical_accuracy'],
            'loop': ['accuracy', 'top_k_categorical_accuracy']
        }
        
        self.model.compile(
            optimizer=optimizer,
            loss=losses,
            loss_weights=loss_weights,
            metrics=metrics
        )
    
    def create_callbacks(self, model_checkpoint_path: str):
        """
        Create training callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=model_checkpoint_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            keras.callbacks.TensorBoard(
                log_dir='./logs',
                histogram_freq=1,
                write_graph=True,
                update_freq='epoch'
            )
        ]
        
        return callbacks
    
    def get_model_summary(self):
        """
        Get model architecture summary
        """
        if self.model is None:
            return "Model not built yet"
        
        return self.model.summary()
    
    def save_architecture(self, filepath: str):
        """
        Save model architecture to JSON
        """
        if self.model is None:
            raise ValueError("Model must be built before saving architecture")
        
        model_json = self.model.to_json()
        with open(filepath, 'w') as json_file:
            json_file.write(model_json)
    
    def load_architecture(self, filepath: str):
        """
        Load model architecture from JSON
        """
        with open(filepath, 'r') as json_file:
            loaded_model_json = json_file.read()
        
        self.model = keras.models.model_from_json(loaded_model_json)


class CustomLossFunction:
    """
    Custom loss function that incorporates business constraints and optimization objectives
    """
    
    def __init__(self, constraints: TrackAllocationConstraints, 
                 alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.3):
        self.constraints = constraints
        self.alpha = alpha  # Weight for classification loss
        self.beta = beta    # Weight for constraint violation penalty
        self.gamma = gamma  # Weight for throughput optimization
    
    def constraint_violation_penalty(self, y_true, y_pred, train_types, track_category):
        """
        Calculate penalty for constraint violations
        """
        batch_size = tf.shape(y_true)[0]
        
        # Create constraint masks
        # This is a simplified version - in practice, you'd pass train_types as input
        mask = tf.ones_like(y_pred)  # Placeholder - should be actual constraint mask
        
        # Penalty for predicting invalid tracks
        invalid_predictions = y_pred * (1 - mask)
        constraint_penalty = tf.reduce_sum(invalid_predictions, axis=1)
        
        return tf.reduce_mean(constraint_penalty)
    
    def throughput_optimization_loss(self, y_pred, features):
        """
        Encourage predictions that maximize throughput
        """
        # Extract relevant features (simplified)
        # In practice, you'd extract speed, priority, etc. from features
        
        # Placeholder for throughput optimization
        # This would penalize assignments that reduce overall throughput
        throughput_loss = tf.constant(0.0)
        
        return throughput_loss
    
    def priority_weighted_loss(self, y_true, y_pred, priorities):
        """
        Weight loss based on train priorities
        """
        # Higher priority trains get higher weight in loss
        priority_weights = tf.expand_dims(priorities, axis=1)
        
        # Standard categorical crossentropy
        ce_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        
        # Weight by priority
        weighted_loss = ce_loss * priority_weights
        
        return tf.reduce_mean(weighted_loss)
    
    def create_loss_function(self, track_category: str):
        """
        Create loss function for specific track category
        """
        def combined_loss(y_true, y_pred):
            # Standard classification loss
            classification_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
            
            # Constraint violation penalty (simplified)
            constraint_loss = tf.reduce_mean(tf.square(y_pred))  # Placeholder
            
            # Throughput optimization (placeholder)
            throughput_loss = tf.constant(0.0)
            
            # Combine losses
            total_loss = (self.alpha * classification_loss + 
                         self.beta * constraint_loss + 
                         self.gamma * throughput_loss)
            
            return total_loss
        
        return combined_loss


class ModelEvaluator:
    """
    Evaluate model performance on track allocation tasks
    """
    
    def __init__(self, model: TrackAllocationModel, constraints: TrackAllocationConstraints):
        self.model = model.model
        self.constraints = constraints
    
    def calculate_allocation_efficiency(self, predictions: Dict, true_labels: Dict):
        """
        Calculate overall allocation efficiency
        """
        total_correct = 0
        total_predictions = 0
        
        for track_type in predictions.keys():
            pred = np.argmax(predictions[track_type], axis=1)
            true = np.argmax(true_labels[track_type], axis=1)
            
            correct = np.sum(pred == true)
            total_correct += correct
            total_predictions += len(pred)
        
        return total_correct / total_predictions if total_predictions > 0 else 0
    
    def calculate_constraint_violations(self, predictions: Dict, train_types: List[str]):
        """
        Calculate percentage of constraint violations
        """
        violations = 0
        total_assignments = 0
        
        batch_size = len(train_types)
        
        for i in range(batch_size):
            train_type = train_types[i]
            
            # Check main_out assignment
            main_out_pred = np.argmax(predictions['main_out'][i]) - 1  # -1 for no assignment offset
            if main_out_pred >= 0:  # If track is assigned
                if not self.constraints.validate_track_assignment(train_type, 'main_out', main_out_pred):
                    violations += 1
                total_assignments += 1
            
            # Check loop assignment
            loop_pred = np.argmax(predictions['loop'][i]) - 1
            if loop_pred >= 0:
                # Determine loop category based on track ID
                if loop_pred < self.constraints.LOOP_LINES_PASSENGER:
                    category = 'loop_passenger'
                else:
                    category = 'loop_goods'
                
                if not self.constraints.validate_track_assignment(train_type, category, loop_pred):
                    violations += 1
                total_assignments += 1
        
        return violations / total_assignments if total_assignments > 0 else 0
    
    def calculate_throughput_metrics(self, predictions: Dict, features: np.ndarray):
        """
        Calculate throughput-related metrics
        """
        # Placeholder for throughput calculation
        # In practice, this would analyze track utilization and train flow
        
        metrics = {
            'average_track_utilization': 0.0,
            'peak_hour_efficiency': 0.0,
            'priority_adherence': 0.0
        }
        
        return metrics
    
    def comprehensive_evaluation(self, test_data: Dict):
        """
        Perform comprehensive model evaluation
        """
        X_test = test_data['X_test']
        targets_test = test_data['targets_test']
        
        # Get predictions
        predictions = self.model.predict(X_test)
        
        # Calculate metrics
        allocation_efficiency = self.calculate_allocation_efficiency(predictions, targets_test)
        
        # For constraint violations, we'd need train types from test data
        # This is simplified for demonstration
        train_types = ['passenger'] * len(X_test)  # Placeholder
        constraint_violations = self.calculate_constraint_violations(predictions, train_types)
        
        throughput_metrics = self.calculate_throughput_metrics(predictions, X_test)
        
        results = {
            'allocation_efficiency': allocation_efficiency,
            'constraint_violations': constraint_violations,
            'throughput_metrics': throughput_metrics,
            'individual_track_accuracy': {}
        }
        
        # Individual track type accuracies
        for track_type in predictions.keys():
            pred = np.argmax(predictions[track_type], axis=1)
            true = np.argmax(targets_test[track_type], axis=1)
            accuracy = np.mean(pred == true)
            results['individual_track_accuracy'][track_type] = accuracy
        
        return results


def create_and_compile_model(input_shape: int) -> TrackAllocationModel:
    """
    Factory function to create and compile the model
    """
    # Initialize constraints
    constraints = TrackAllocationConstraints()
    
    # Create model
    model = TrackAllocationModel(input_shape, constraints)
    model.build_model()
    model.compile_model()
    
    return model


# Example usage
if __name__ == "__main__":
    # Test model creation
    input_shape = 18  # Example feature count
    model = create_and_compile_model(input_shape)
    
    print("Model created successfully!")
    print(model.get_model_summary())
    
    # Test custom loss function
    constraints = TrackAllocationConstraints()
    loss_fn = CustomLossFunction(constraints)
    print("Custom loss function created successfully!")