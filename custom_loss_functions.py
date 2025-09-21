import tensorflow as tf
import numpy as np
from typing import Dict, List, Tuple
from track_constraints import TrackAllocationConstraints

class AdvancedLossFunction:
    """
    Advanced loss function that incorporates multiple optimization objectives:
    1. Track allocation accuracy
    2. Business constraint adherence  
    3. Throughput maximization
    4. Delay minimization
    5. Priority-based weighting
    """
    
    def __init__(self, constraints: TrackAllocationConstraints,
                 weights: Dict[str, float] = None):
        self.constraints = constraints
        
        # Default loss component weights
        self.weights = weights or {
            'classification': 1.0,    # Base classification accuracy
            'constraint': 0.8,        # Business rule adherence
            'throughput': 0.6,        # Throughput optimization
            'delay': 0.4,             # Delay minimization
            'priority': 0.5,          # Priority adherence
            'utilization': 0.3        # Track utilization balance
        }
    
    @tf.function
    def classification_loss(self, y_true, y_pred):
        """
        Standard categorical crossentropy loss
        """
        return tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    
    @tf.function 
    def constraint_violation_loss(self, y_pred, constraint_mask):
        """
        Penalize predictions that violate business constraints
        
        Args:
            y_pred: Model predictions [batch_size, num_tracks]
            constraint_mask: Binary mask [batch_size, num_tracks] (1=allowed, 0=forbidden)
        """
        # Penalty for assigning forbidden tracks
        violation_penalty = y_pred * (1.0 - constraint_mask)
        
        # Sum violations per sample, then average across batch
        violation_score = tf.reduce_sum(violation_penalty, axis=1)
        return tf.reduce_mean(violation_score)
    
    @tf.function
    def throughput_optimization_loss(self, y_pred, speed_features, length_features):
        """
        Encourage assignments that maximize throughput
        
        Args:
            y_pred: Track assignment predictions [batch_size, num_tracks]
            speed_features: Train speeds [batch_size, 1]
            length_features: Train lengths [batch_size, 1]
        """
        # Normalize features
        speed_norm = tf.clip_by_value(speed_features / 160.0, 0.0, 1.0)  # Max speed 160 km/h
        length_norm = tf.clip_by_value(length_features / 1000.0, 0.0, 1.0)  # Max length 1000 km
        
        # Throughput score: higher speed, shorter length = better throughput
        throughput_score = speed_norm * (1.0 - length_norm * 0.5)
        
        # Weight predictions by throughput potential
        # Higher throughput trains should get better track assignments
        track_quality_weights = tf.range(tf.shape(y_pred)[1], dtype=tf.float32)
        track_quality_weights = track_quality_weights / tf.reduce_max(track_quality_weights)
        track_quality_weights = tf.expand_dims(track_quality_weights, 0)  # [1, num_tracks]
        
        # Expected track quality based on predictions
        expected_quality = tf.reduce_sum(y_pred * track_quality_weights, axis=1, keepdims=True)
        
        # Loss: negative correlation between throughput potential and track quality
        throughput_loss = -tf.reduce_mean(throughput_score * expected_quality)
        
        return throughput_loss
    
    @tf.function
    def delay_minimization_loss(self, y_pred, dwell_time, headway_buffer, is_peak):
        """
        Minimize delays by considering dwell time, headway buffer, and peak hours
        """
        # Total occupancy time per train
        occupancy_time = dwell_time + headway_buffer
        
        # Peak hour penalty multiplier
        peak_multiplier = tf.where(is_peak > 0.5, 1.5, 1.0)
        
        # Normalized delay score (higher = more delay)
        delay_score = tf.clip_by_value(occupancy_time / 30.0, 0.0, 1.0) * peak_multiplier
        
        # Track congestion weights (assume later tracks in sequence are more congested)
        congestion_weights = tf.range(tf.shape(y_pred)[1], dtype=tf.float32)
        congestion_weights = 1.0 + (congestion_weights / tf.reduce_max(congestion_weights)) * 0.5
        congestion_weights = tf.expand_dims(congestion_weights, 0)  # [1, num_tracks]
        
        # Expected congestion based on predictions
        expected_congestion = tf.reduce_sum(y_pred * congestion_weights, axis=1, keepdims=True)
        
        # Delay loss: minimize delay * expected congestion
        delay_loss = tf.reduce_mean(delay_score * expected_congestion)
        
        return delay_loss
    
    @tf.function
    def priority_adherence_loss(self, y_pred, priority_scores):
        """
        Ensure high priority trains get better track assignments
        """
        # Track quality weights (earlier tracks = better quality)
        num_tracks = tf.shape(y_pred)[1]
        track_quality = tf.reverse(tf.range(num_tracks, dtype=tf.float32), axis=[0])
        track_quality = track_quality / tf.reduce_max(track_quality)
        track_quality = tf.expand_dims(track_quality, 0)  # [1, num_tracks]
        
        # Expected track quality for each train
        expected_quality = tf.reduce_sum(y_pred * track_quality, axis=1, keepdims=True)
        
        # Priority loss: negative correlation between priority and track quality
        priority_loss = -tf.reduce_mean(priority_scores * expected_quality)
        
        return priority_loss
    
    @tf.function
    def track_utilization_balance_loss(self, y_pred, current_utilization):
        """
        Balance track utilization to prevent overloading specific tracks
        """
        # Current utilization per track [num_tracks]
        utilization_expanded = tf.expand_dims(current_utilization, 0)  # [1, num_tracks]
        
        # Expected additional utilization based on predictions
        additional_utilization = tf.reduce_sum(y_pred, axis=0)  # [num_tracks]
        
        # Total expected utilization
        total_utilization = current_utilization + additional_utilization
        
        # Penalty for imbalanced utilization (variance)
        mean_utilization = tf.reduce_mean(total_utilization)
        utilization_variance = tf.reduce_mean(tf.square(total_utilization - mean_utilization))
        
        return utilization_variance
    
    def create_combined_loss_function(self, track_type: str):
        """
        Create combined loss function for specific track type
        """
        @tf.function
        def combined_loss(y_true, y_pred, 
                         constraint_mask=None,
                         speed_features=None, 
                         length_features=None,
                         dwell_time=None,
                         headway_buffer=None,
                         is_peak=None,
                         priority_scores=None,
                         current_utilization=None):
            
            # 1. Classification loss (base)
            class_loss = self.classification_loss(y_true, y_pred)
            total_loss = self.weights['classification'] * class_loss
            
            # 2. Constraint violation loss
            if constraint_mask is not None:
                constraint_loss = self.constraint_violation_loss(y_pred, constraint_mask)
                total_loss += self.weights['constraint'] * constraint_loss
            
            # 3. Throughput optimization loss
            if speed_features is not None and length_features is not None:
                throughput_loss = self.throughput_optimization_loss(y_pred, speed_features, length_features)
                total_loss += self.weights['throughput'] * throughput_loss
            
            # 4. Delay minimization loss
            if all(x is not None for x in [dwell_time, headway_buffer, is_peak]):
                delay_loss = self.delay_minimization_loss(y_pred, dwell_time, headway_buffer, is_peak)
                total_loss += self.weights['delay'] * delay_loss
            
            # 5. Priority adherence loss
            if priority_scores is not None:
                priority_loss = self.priority_adherence_loss(y_pred, priority_scores)
                total_loss += self.weights['priority'] * priority_loss
            
            # 6. Track utilization balance loss
            if current_utilization is not None:
                utilization_loss = self.track_utilization_balance_loss(y_pred, current_utilization)
                total_loss += self.weights['utilization'] * utilization_loss
            
            return total_loss
        
        return combined_loss
    
    def create_simplified_loss_function(self, track_type: str):
        """
        Create simplified version that works with standard Keras training
        """
        @tf.function
        def simplified_loss(y_true, y_pred):
            # Base classification loss
            class_loss = self.classification_loss(y_true, y_pred)
            
            # Add a simple regularization term to encourage balanced predictions
            prediction_entropy = -tf.reduce_sum(y_pred * tf.math.log(y_pred + 1e-8), axis=1)
            entropy_loss = -tf.reduce_mean(prediction_entropy)  # Negative because we want higher entropy
            
            # Combine losses
            total_loss = class_loss + 0.1 * entropy_loss
            
            return total_loss
        
        return simplified_loss


class MultiObjectiveLoss:
    """
    Multi-objective loss function using weighted sum approach
    """
    
    def __init__(self, constraints: TrackAllocationConstraints):
        self.constraints = constraints
        self.advanced_loss = AdvancedLossFunction(constraints)
    
    def compute_all_objectives(self, y_true, y_pred, train_data: Dict):
        """
        Compute all objective functions
        """
        objectives = {}
        
        # Accuracy objective
        objectives['accuracy'] = -tf.keras.metrics.categorical_accuracy(y_true, y_pred)  # Negative for minimization
        
        # Constraint violation objective
        if 'constraint_mask' in train_data:
            objectives['constraints'] = self.advanced_loss.constraint_violation_loss(
                y_pred, train_data['constraint_mask']
            )
        
        # Throughput objective
        if 'speed' in train_data and 'length' in train_data:
            objectives['throughput'] = self.advanced_loss.throughput_optimization_loss(
                y_pred, train_data['speed'], train_data['length']
            )
        
        # Delay objective
        if all(key in train_data for key in ['dwell_time', 'headway_buffer', 'is_peak']):
            objectives['delay'] = self.advanced_loss.delay_minimization_loss(
                y_pred, train_data['dwell_time'], train_data['headway_buffer'], train_data['is_peak']
            )
        
        return objectives
    
    def weighted_sum_loss(self, objectives: Dict, weights: Dict):
        """
        Compute weighted sum of objectives
        """
        total_loss = tf.constant(0.0, dtype=tf.float32)
        
        for obj_name, obj_value in objectives.items():
            weight = weights.get(obj_name, 1.0)
            total_loss += weight * obj_value
        
        return total_loss


class AdaptiveLossFunction:
    """
    Adaptive loss function that adjusts weights during training
    """
    
    def __init__(self, constraints: TrackAllocationConstraints, 
                 initial_weights: Dict = None):
        self.constraints = constraints
        self.advanced_loss = AdvancedLossFunction(constraints)
        
        # Initialize adaptive weights
        self.weights = tf.Variable(
            initial_value=[1.0, 0.8, 0.6, 0.4, 0.5],  # [classification, constraint, throughput, delay, priority]
            trainable=False,  # Updated manually based on performance
            name="adaptive_weights"
        )
        
        self.loss_history = {
            'classification': [],
            'constraint': [],
            'throughput': [],
            'delay': [], 
            'priority': []
        }
    
    def update_weights(self, current_losses: Dict, target_improvements: Dict = None):
        """
        Update loss weights based on current performance
        """
        if target_improvements is None:
            target_improvements = {
                'classification': 0.1,
                'constraint': 0.05,
                'throughput': 0.03,
                'delay': 0.02,
                'priority': 0.02
            }
        
        # Simple adaptive strategy: increase weight if not improving enough
        new_weights = []
        weight_names = ['classification', 'constraint', 'throughput', 'delay', 'priority']
        
        for i, loss_name in enumerate(weight_names):
            current_weight = self.weights[i].numpy()
            
            if loss_name in current_losses and loss_name in self.loss_history:
                recent_losses = self.loss_history[loss_name][-5:]  # Last 5 epochs
                
                if len(recent_losses) >= 2:
                    recent_improvement = recent_losses[0] - recent_losses[-1]
                    target_improvement = target_improvements.get(loss_name, 0.01)
                    
                    if recent_improvement < target_improvement:
                        # Not improving enough, increase weight
                        current_weight = min(2.0, current_weight * 1.1)
                    else:
                        # Improving well, slightly decrease weight
                        current_weight = max(0.1, current_weight * 0.95)
            
            new_weights.append(current_weight)
        
        # Update weights
        self.weights.assign(new_weights)
        
        # Update history
        for loss_name, loss_value in current_losses.items():
            if loss_name in self.loss_history:
                self.loss_history[loss_name].append(float(loss_value))
                # Keep only last 20 values
                self.loss_history[loss_name] = self.loss_history[loss_name][-20:]
    
    def create_adaptive_loss(self, track_type: str):
        """
        Create adaptive loss function
        """
        @tf.function
        def adaptive_loss(y_true, y_pred):
            # Compute individual losses
            class_loss = self.advanced_loss.classification_loss(y_true, y_pred)
            
            # Simple constraint approximation (no mask available in this context)
            constraint_loss = tf.reduce_mean(tf.reduce_max(y_pred, axis=1))  # Penalty for overconfident predictions
            
            # Simple throughput approximation
            throughput_loss = -tf.reduce_mean(tf.reduce_sum(y_pred * tf.range(tf.shape(y_pred)[1], dtype=tf.float32), axis=1))
            
            # Simple delay approximation
            delay_loss = tf.reduce_mean(y_pred[:, -3:])  # Penalty for using last few tracks (assumed congested)
            
            # Simple priority approximation (encourage using first few tracks for high predictions)
            priority_loss = -tf.reduce_mean(y_pred[:, :3])  # Reward using first few tracks
            
            # Weighted combination
            total_loss = (
                self.weights[0] * class_loss +
                self.weights[1] * constraint_loss +
                self.weights[2] * throughput_loss +
                self.weights[3] * delay_loss +
                self.weights[4] * priority_loss
            )
            
            return total_loss
        
        return adaptive_loss


# Utility functions for loss function integration
def create_loss_functions_for_model(constraints: TrackAllocationConstraints, 
                                   loss_type: str = "advanced") -> Dict:
    """
    Create appropriate loss functions for each output head
    """
    if loss_type == "simple":
        # Simple categorical crossentropy
        return {
            'main_in': 'categorical_crossentropy',
            'main_out': 'categorical_crossentropy', 
            'loop': 'categorical_crossentropy'
        }
    
    elif loss_type == "simplified_custom":
        # Simplified custom loss
        advanced_loss = AdvancedLossFunction(constraints)
        return {
            'main_in': advanced_loss.create_simplified_loss_function('main_in'),
            'main_out': advanced_loss.create_simplified_loss_function('main_out'),
            'loop': advanced_loss.create_simplified_loss_function('loop')
        }
    
    elif loss_type == "adaptive":
        # Adaptive loss
        adaptive_loss = AdaptiveLossFunction(constraints)
        return {
            'main_in': adaptive_loss.create_adaptive_loss('main_in'),
            'main_out': adaptive_loss.create_adaptive_loss('main_out'),
            'loop': adaptive_loss.create_adaptive_loss('loop'),
            '_adaptive_loss_obj': adaptive_loss  # Return object for weight updates
        }
    
    else:  # "advanced"
        # Full advanced loss (requires additional inputs)
        advanced_loss = AdvancedLossFunction(constraints)
        return {
            'main_in': advanced_loss.create_combined_loss_function('main_in'),
            'main_out': advanced_loss.create_combined_loss_function('main_out'),
            'loop': advanced_loss.create_combined_loss_function('loop'),
            '_advanced_loss_obj': advanced_loss  # Return object for custom training
        }


# Example usage and testing
if __name__ == "__main__":
    # Test loss functions
    constraints = TrackAllocationConstraints()
    
    # Test simplified loss
    advanced_loss = AdvancedLossFunction(constraints)
    simplified_loss_fn = advanced_loss.create_simplified_loss_function('main_out')
    
    # Create dummy data
    y_true = tf.constant([[0, 1, 0, 0, 0]], dtype=tf.float32)
    y_pred = tf.constant([[0.1, 0.7, 0.1, 0.05, 0.05]], dtype=tf.float32)
    
    loss_value = simplified_loss_fn(y_true, y_pred)
    print(f"Simplified loss value: {loss_value.numpy()}")
    
    # Test adaptive loss
    adaptive_loss = AdaptiveLossFunction(constraints)
    adaptive_loss_fn = adaptive_loss.create_adaptive_loss('main_out')
    
    adaptive_loss_value = adaptive_loss_fn(y_true, y_pred)
    print(f"Adaptive loss value: {adaptive_loss_value.numpy()}")
    
    print("Loss functions created and tested successfully!")