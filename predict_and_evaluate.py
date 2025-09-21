#!/usr/bin/env python3
"""
Track Allocation Model - Prediction and Evaluation Script

This script provides functions to make predictions using the trained model
and evaluate its performance on real-world track allocation scenarios.

Usage:
    python predict_and_evaluate.py --model_path model.h5 --data_path test_data.csv
"""

import argparse
import os
import json
import pandas as pd
import numpy as np
import tensorflow as tf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_preprocessing import TrainDataPreprocessor, load_and_preprocess_data
from track_constraints import TrackAllocationConstraints, SchedulingOptimizer
from model_architecture import TrackAllocationModel, ModelEvaluator
from train_model_weather import create_sample_data_with_weather
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class SimpleTrackPreprocessor:
    """Simplified preprocessor that generates exactly 19 features for model compatibility"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        
    def preprocess_data(self, df: pd.DataFrame, fit: bool = False) -> Tuple[np.ndarray, Optional[Dict]]:
        """Preprocess train data to exactly 19 features"""
        df_processed = df.copy()
        
        # Ensure arrival_time is datetime
        if 'arrival_time' in df_processed.columns:
            df_processed['arrival_time'] = pd.to_datetime(df_processed['arrival_time'])
        
        # Basic features (8 features)
        features = []
        
        # 1. Priority (normalized)
        priority = df_processed.get('priority', pd.Series([3] * len(df_processed)))
        features.append(priority / 5.0)  # Normalize to [0, 1]
        
        # 2-3. Train type encoding (2 features: is_passenger_type, is_goods_type)
        train_type = df_processed.get('train_type', pd.Series(['passenger'] * len(df_processed)))
        is_passenger_type = train_type.isin(['passenger', 'express', 'local']).astype(float)
        is_goods_type = train_type.isin(['goods', 'freight']).astype(float)
        features.extend([is_passenger_type, is_goods_type])
        
        # 4-5. Time features (2 features)
        if 'arrival_time' in df_processed.columns:
            hour = df_processed['arrival_time'].dt.hour / 24.0  # Normalize to [0, 1]
            is_peak = ((df_processed['arrival_time'].dt.hour >= 7) & (df_processed['arrival_time'].dt.hour <= 10) | 
                      (df_processed['arrival_time'].dt.hour >= 17) & (df_processed['arrival_time'].dt.hour <= 20)).astype(float)
        else:
            hour = pd.Series([0.5] * len(df_processed))  # Default to noon
            is_peak = pd.Series([0.0] * len(df_processed))
        features.extend([hour, is_peak])
        
        # 6-8. Physical characteristics (3 features)
        length_km = df_processed.get('length_km', pd.Series([400.0] * len(df_processed))) / 1000.0  # Normalize
        speed_kmph = df_processed.get('speed_kmph', pd.Series([100.0] * len(df_processed))) / 200.0  # Normalize
        dwell_time = df_processed.get('dwell_time_min', pd.Series([10.0] * len(df_processed))) / 60.0  # Normalize
        features.extend([length_km, speed_kmph, dwell_time])
        
        # 9-11. Operational features (3 features)
        headway_buffer = df_processed.get('headway_buffer_min', pd.Series([5.0] * len(df_processed))) / 30.0  # Normalize
        occupancy_time = (df_processed.get('dwell_time_min', pd.Series([10.0] * len(df_processed))) + 
                         df_processed.get('headway_buffer_min', pd.Series([5.0] * len(df_processed)))) / 90.0  # Normalize
        efficiency = speed_kmph * (1.0 / (occupancy_time + 0.01))  # Speed efficiency
        features.extend([headway_buffer, occupancy_time, efficiency])
        
        # 12-16. Weather features (5 features)
        weather_temp = df_processed.get('weather_temperature', pd.Series([25.0] * len(df_processed))) / 50.0  # Normalize
        weather_precip = df_processed.get('weather_precipitation', pd.Series([0.0] * len(df_processed))) / 50.0  # Normalize
        weather_wind = df_processed.get('weather_wind_speed', pd.Series([10.0] * len(df_processed))) / 100.0  # Normalize
        weather_visibility = df_processed.get('weather_visibility', pd.Series([10.0] * len(df_processed))) / 20.0  # Normalize
        weather_impact = df_processed.get('weather_overall_severity', pd.Series([0.1] * len(df_processed)))  # Already normalized
        features.extend([weather_temp, weather_precip, weather_wind, weather_visibility, weather_impact])
        
        # 17-19. Track eligibility features (3 features)
        eligible_main_out = train_type.isin(['express', 'passenger']).astype(float)
        eligible_loop_passenger = train_type.isin(['express', 'passenger', 'local']).astype(float) 
        eligible_loop_goods = train_type.isin(['goods', 'freight']).astype(float)
        features.extend([eligible_main_out, eligible_loop_passenger, eligible_loop_goods])
        
        # Convert to numpy array
        X = np.column_stack(features)
        
        # Fit/transform with scaler
        if fit:
            X = self.scaler.fit_transform(X)
            self.is_fitted = True
        elif self.is_fitted:
            X = self.scaler.transform(X)
        
        # Create dummy targets for compatibility
        y = None
        if fit:
            y = {
                'main_in': np.random.randint(0, 5, len(df_processed)),
                'main_out': np.random.randint(0, 13, len(df_processed)),
                'loop': np.random.randint(0, 15, len(df_processed))
            }
        
        return X, y

class TrackAllocationPredictor:
    """
    Main predictor class for making track allocation decisions
    """
    
    def __init__(self, model_path: str, preprocessor_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None
        self.preprocessor = None
        self.constraints = TrackAllocationConstraints()
        self._preprocessor_fitted = False
        
        # Load model
        self.load_model()
        
        # Load or create preprocessor
        if preprocessor_path and os.path.exists(preprocessor_path):
            self.load_preprocessor(preprocessor_path)
        else:
            print("Warning: No preprocessor provided, creating new one")
            self.preprocessor = SimpleTrackPreprocessor()  # Use simple preprocessor for compatibility
            self._fit_preprocessor_on_sample_data()
    
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from: {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            raise
    
    def load_preprocessor(self, preprocessor_path: str):
        """Load preprocessor from pickle file"""
        import pickle
        try:
            with open(preprocessor_path, 'rb') as f:
                self.preprocessor = pickle.load(f)
            self._preprocessor_fitted = True
            print(f"Preprocessor loaded from: {preprocessor_path}")
        except Exception as e:
            print(f"Error loading preprocessor: {str(e)}")
            self.preprocessor = TrainDataPreprocessor()
    
    def _fit_preprocessor_on_sample_data(self):
        """Fit preprocessor on sample training data"""
        try:
            # Generate sample data to fit the preprocessor
            print("Fitting preprocessor on sample data...")
            sample_data, weather_data = create_sample_data_with_weather(100)  # Generate 100 samples
            
            # Fit the preprocessor
            X, y = self.preprocessor.preprocess_data(sample_data, fit=True)
            self._preprocessor_fitted = True
            print(f"Preprocessor fitted successfully, output shape: {X.shape}")
            
        except Exception as e:
            print(f"Error fitting preprocessor: {str(e)}")
            raise
    
    def _add_default_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add default weather features for prediction"""
        df_weather = df.copy()
        n_samples = len(df)
        
        # Default moderate weather conditions
        df_weather['weather_temperature'] = np.full(n_samples, 25.0)  # 25°C
        df_weather['weather_humidity'] = np.full(n_samples, 60.0)     # 60%
        df_weather['weather_precipitation'] = np.full(n_samples, 0.0)  # No rain
        df_weather['weather_wind_speed'] = np.full(n_samples, 10.0)    # Light wind
        df_weather['weather_visibility'] = np.full(n_samples, 10.0)    # Good visibility
        df_weather['weather_pressure'] = np.full(n_samples, 1013.0)   # Standard pressure
        
        # Default low impact scores for moderate weather
        df_weather['weather_speed_impact'] = np.full(n_samples, 0.1)
        df_weather['weather_safety_impact'] = np.full(n_samples, 0.05)
        df_weather['weather_capacity_impact'] = np.full(n_samples, 0.05)
        df_weather['weather_delay_risk'] = np.full(n_samples, 0.1)
        df_weather['weather_overall_severity'] = np.full(n_samples, 0.075)
        
        # Clear weather conditions
        df_weather['weather_is_clear'] = np.ones(n_samples, dtype=int)
        df_weather['weather_is_cloudy'] = np.zeros(n_samples, dtype=int)
        df_weather['weather_is_rainy'] = np.zeros(n_samples, dtype=int)
        df_weather['weather_is_snowy'] = np.zeros(n_samples, dtype=int)
        df_weather['weather_is_foggy'] = np.zeros(n_samples, dtype=int)
        df_weather['weather_is_stormy'] = np.zeros(n_samples, dtype=int)
        
        # Current time-based features
        current_time = datetime.now()
        df_weather['weather_season'] = (current_time.month - 1) // 3
        df_weather['weather_is_weekend'] = int(current_time.weekday() >= 5)
        df_weather['weather_hour'] = current_time.hour
        
        return df_weather
    
    def predict_single_train(self, train_data: Dict) -> Dict:
        """
        Predict track allocation for a single train
        
        Args:
            train_data: Dictionary containing train information
            
        Returns:
            Dictionary with track predictions and confidence scores
        """
        # Ensure preprocessor is fitted
        if not self._preprocessor_fitted:
            self._fit_preprocessor_on_sample_data()
        
        # Convert to DataFrame for preprocessing
        df = pd.DataFrame([train_data])
        
        # Add default values for missing fields
        required_fields = {
            'train_id': 'PRED001',
            'train_type': 'passenger',
            'priority': 3,
            'arrival_time': datetime.now().isoformat(),
            'dwell_time_min': 10.0,
            'length_km': 400.0,
            'speed_kmph': 100.0,
            'headway_buffer_min': 5.0
        }
        
        for field, default_value in required_fields.items():
            if field not in df.columns or df[field].isna().any():
                df[field] = df[field].fillna(default_value) if field in df.columns else default_value
        
        # Add weather features if not present (using current weather or defaults)
        if not any(col.startswith('weather_') for col in df.columns):
            df = self._add_default_weather_features(df)
        
        # Preprocess data
        X, _ = self.preprocessor.preprocess_data(df, fit=False)
        
        # Make prediction
        predictions = self.model.predict(X, verbose=0)
        
        # Process predictions
        result = {
            'train_id': train_data.get('train_id', 'unknown'),
            'train_type': train_data.get('train_type', 'unknown'),
            'predictions': {},
            'recommended_allocation': {},
            'confidence_scores': {}
        }
        
        # Process each track type prediction
        track_names = ['main_in', 'main_out', 'loop']
        
        for i, track_type in enumerate(track_names):
            if i < len(predictions):
                # Get prediction probabilities
                pred_output = list(predictions.values())[i] if isinstance(predictions, dict) else predictions[i]
                probabilities = pred_output[0]  # First (and only) sample
                
                # Get top prediction
                top_track_idx = np.argmax(probabilities)
                top_confidence = probabilities[top_track_idx]
                
                # Convert index to actual track number
                # For track allocation, index 0 usually means "no assignment"
                # But let's allow actual track assignments
                if track_type == 'main_in' and top_track_idx < 4:  # 4 main IN tracks (0-3)
                    recommended_track = top_track_idx
                elif track_type == 'main_out' and top_track_idx < 12:  # 12 main OUT tracks (0-11)
                    recommended_track = top_track_idx
                elif track_type == 'loop' and top_track_idx < 14:  # 14 loop tracks (0-13)
                    recommended_track = top_track_idx
                else:
                    recommended_track = None  # No valid assignment
                
                result['predictions'][track_type] = probabilities.tolist()
                result['recommended_allocation'][track_type] = recommended_track
                result['confidence_scores'][track_type] = float(top_confidence)
            else:
                # Fallback if prediction output doesn't match expected structure
                result['predictions'][track_type] = []
                result['recommended_allocation'][track_type] = None
                result['confidence_scores'][track_type] = 0.0
        
        # Validate recommendations against constraints
        result['constraint_violations'] = self._validate_allocation(
            train_data.get('train_type', 'passenger'),
            result['recommended_allocation']
        )
        
        return result
    
    def predict_batch(self, trains_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict track allocations for a batch of trains
        
        Args:
            trains_df: DataFrame containing train data
            
        Returns:
            DataFrame with original data plus predictions
        """
        # Ensure preprocessor is fitted
        if not self._preprocessor_fitted:
            self._fit_preprocessor_on_sample_data()
            
        results = trains_df.copy()
        
        # Preprocess data
        X, _ = self.preprocessor.preprocess_data(trains_df, fit=False)
        
        # Make predictions
        predictions = self.model.predict(X, verbose=0)
        
        # Process predictions for each train
        for track_type, pred in predictions.items():
            # Get recommended tracks (argmax - 1 for offset)
            recommended_tracks = np.argmax(pred, axis=1) - 1
            recommended_tracks[recommended_tracks < 0] = -1  # No assignment
            
            # Get confidence scores
            confidence_scores = np.max(pred, axis=1)
            
            # Add to results
            results[f'predicted_{track_type}_track'] = recommended_tracks
            results[f'{track_type}_confidence'] = confidence_scores
        
        # Validate constraints for each train
        violations = []
        for idx, row in results.iterrows():
            allocation = {
                'main_in': row['predicted_main_in_track'] if row['predicted_main_in_track'] >= 0 else None,
                'main_out': row['predicted_main_out_track'] if row['predicted_main_out_track'] >= 0 else None,
                'loop': row['predicted_loop_track'] if row['predicted_loop_track'] >= 0 else None
            }
            violation_count = self._validate_allocation(row['train_type'], allocation)
            violations.append(violation_count)
        
        results['constraint_violations'] = violations
        
        return results
    
    def predict_optimal_schedule(self, trains_df: pd.DataFrame, 
                               time_horizon_hours: int = 24) -> Dict:
        """
        Predict optimal schedule for a set of trains over a time horizon
        
        Args:
            trains_df: DataFrame with train data
            time_horizon_hours: Time horizon for scheduling
            
        Returns:
            Dictionary with scheduling results and metrics
        """
        print(f"Optimizing schedule for {len(trains_df)} trains over {time_horizon_hours} hours")
        
        # Sort trains by arrival time and priority
        sorted_trains = trains_df.sort_values(['arrival_time', 'priority']).reset_index(drop=True)
        
        # Get predictions for all trains
        predictions_df = self.predict_batch(sorted_trains)
        
        # Create scheduling optimizer
        optimizer = SchedulingOptimizer(self.constraints)
        
        # Reset track occupancy
        self.constraints.reset_occupancy()
        
        # Apply greedy scheduling as baseline
        baseline_schedule = optimizer.greedy_track_assignment(predictions_df)
        
        # Calculate metrics
        total_trains = len(predictions_df)
        successful_assignments = len(baseline_schedule[baseline_schedule['assignment_score'] > 0])
        
        # Track utilization statistics
        track_stats = self.constraints.get_track_statistics()
        
        # Calculate throughput metrics
        total_throughput = 0
        total_delay = 0
        constraint_violations = 0
        
        for _, train in baseline_schedule.iterrows():
            if train['assignment_score'] > 0:
                # Estimate throughput contribution
                speed_factor = train.get('speed_kmph', 80) / 160.0
                length_factor = max(0.1, 1.0 - train.get('length_km', 500) / 1000.0)
                total_throughput += speed_factor * length_factor
                
                # Estimate delay
                occupancy_time = train.get('dwell_time_min', 10) + train.get('headway_buffer_min', 5)
                total_delay += occupancy_time
            
            # Count constraint violations
            constraint_violations += train.get('constraint_violations', 0)
        
        results = {
            'schedule': baseline_schedule,
            'metrics': {
                'total_trains': total_trains,
                'successful_assignments': successful_assignments,
                'assignment_rate': successful_assignments / total_trains if total_trains > 0 else 0,
                'average_throughput': total_throughput / successful_assignments if successful_assignments > 0 else 0,
                'average_delay_minutes': total_delay / successful_assignments if successful_assignments > 0 else 0,
                'constraint_violation_rate': constraint_violations / total_trains if total_trains > 0 else 0,
                'track_utilization': track_stats
            },
            'recommendations': self._generate_recommendations(baseline_schedule, track_stats)
        }
        
        return results
    
    def _validate_allocation(self, train_type: str, allocation: Dict) -> int:
        """Validate track allocation against business constraints"""
        violations = 0
        
        # Check main_out assignment
        if allocation.get('main_out') is not None:
            if not self.constraints.validate_track_assignment(
                train_type, 'main_out', allocation['main_out']
            ):
                violations += 1
        
        # Check loop assignment
        if allocation.get('loop') is not None:
            loop_track = allocation['loop']
            if loop_track < self.constraints.LOOP_LINES_PASSENGER:
                category = 'loop_passenger'
            else:
                category = 'loop_goods'
            
            if not self.constraints.validate_track_assignment(train_type, category, loop_track):
                violations += 1
        
        return violations
    
    def _generate_recommendations(self, schedule_df: pd.DataFrame, track_stats: Dict) -> List[str]:
        """Generate operational recommendations based on schedule analysis"""
        recommendations = []
        
        # Track utilization recommendations
        main_out_util = track_stats['main_out_utilization']['average']
        if main_out_util > 0.8:
            recommendations.append(
                "High utilization on main out tracks. Consider increasing headway buffers or redistributing load."
            )
        elif main_out_util < 0.3:
            recommendations.append(
                "Low utilization on main out tracks. Capacity available for additional services."
            )
        
        # Loop track recommendations
        loop_util = track_stats['loop_utilization']['average']
        if loop_util > 0.9:
            recommendations.append(
                "Loop tracks approaching capacity. Consider priority-based scheduling adjustments."
            )
        
        # Constraint violation recommendations
        violation_rate = schedule_df['constraint_violations'].mean()
        if violation_rate > 0.1:
            recommendations.append(
                f"High constraint violation rate ({violation_rate:.2%}). Review train type classifications and track eligibility rules."
            )
        
        # Assignment success recommendations
        success_rate = (schedule_df['assignment_score'] > 0).mean()
        if success_rate < 0.9:
            recommendations.append(
                f"Low assignment success rate ({success_rate:.2%}). Consider capacity expansion or schedule adjustments."
            )
        
        return recommendations


class PerformanceAnalyzer:
    """
    Analyze model performance and generate detailed reports
    """
    
    def __init__(self, predictor: TrackAllocationPredictor):
        self.predictor = predictor
        self.constraints = predictor.constraints
    
    def analyze_prediction_accuracy(self, test_df: pd.DataFrame, 
                                  true_labels: Dict[str, str]) -> Dict:
        """
        Analyze prediction accuracy against ground truth
        
        Args:
            test_df: Test data DataFrame
            true_labels: Dictionary mapping track types to column names with true labels
        """
        predictions_df = self.predictor.predict_batch(test_df)
        
        results = {
            'overall_accuracy': {},
            'per_track_accuracy': {},
            'confusion_matrices': {},
            'precision_recall': {}
        }
        
        for track_type, true_col in true_labels.items():
            if true_col not in test_df.columns:
                continue
            
            pred_col = f'predicted_{track_type}_track'
            if pred_col not in predictions_df.columns:
                continue
            
            # Get true and predicted values
            y_true = test_df[true_col].fillna(-1).astype(int)
            y_pred = predictions_df[pred_col].fillna(-1).astype(int)
            
            # Calculate accuracy
            accuracy = np.mean(y_true == y_pred)
            results['per_track_accuracy'][track_type] = accuracy
            
            # Calculate confusion matrix
            from sklearn.metrics import confusion_matrix, classification_report
            
            cm = confusion_matrix(y_true, y_pred)
            results['confusion_matrices'][track_type] = cm.tolist()
            
            # Generate classification report
            try:
                report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                results['precision_recall'][track_type] = report
            except Exception as e:
                print(f"Warning: Could not generate classification report for {track_type}: {e}")
        
        # Overall accuracy
        if results['per_track_accuracy']:
            results['overall_accuracy'] = np.mean(list(results['per_track_accuracy'].values()))
        
        return results
    
    def analyze_constraint_compliance(self, test_df: pd.DataFrame) -> Dict:
        """Analyze how well the model adheres to business constraints"""
        
        predictions_df = self.predictor.predict_batch(test_df)
        
        total_predictions = len(predictions_df)
        total_violations = predictions_df['constraint_violations'].sum()
        violation_rate = total_violations / total_predictions if total_predictions > 0 else 0
        
        # Analyze violations by train type
        violation_by_type = predictions_df.groupby('train_type')['constraint_violations'].agg([
            'count', 'sum', 'mean'
        ]).round(4)
        
        return {
            'overall_violation_rate': violation_rate,
            'total_violations': int(total_violations),
            'total_predictions': total_predictions,
            'violations_by_train_type': violation_by_type.to_dict(),
            'compliant_predictions': int(total_predictions - total_violations)
        }
    
    def analyze_operational_efficiency(self, schedule_results: Dict) -> Dict:
        """Analyze operational efficiency metrics"""
        
        metrics = schedule_results['metrics']
        schedule_df = schedule_results['schedule']
        
        # Calculate detailed efficiency metrics
        efficiency_analysis = {
            'throughput_analysis': {
                'average_throughput_score': metrics.get('average_throughput', 0),
                'throughput_distribution': self._analyze_throughput_distribution(schedule_df)
            },
            'delay_analysis': {
                'average_delay_minutes': metrics.get('average_delay_minutes', 0),
                'delay_distribution': self._analyze_delay_distribution(schedule_df)
            },
            'utilization_analysis': {
                'track_utilization': metrics.get('track_utilization', {}),
                'utilization_balance': self._analyze_utilization_balance(metrics.get('track_utilization', {}))
            },
            'priority_analysis': self._analyze_priority_adherence(schedule_df)
        }
        
        return efficiency_analysis
    
    def _analyze_throughput_distribution(self, schedule_df: pd.DataFrame) -> Dict:
        """Analyze throughput distribution across different train types"""
        
        throughput_by_type = {}
        
        for train_type in schedule_df['train_type'].unique():
            type_trains = schedule_df[schedule_df['train_type'] == train_type]
            
            if len(type_trains) > 0:
                # Calculate throughput scores
                speed_scores = type_trains.get('speed_kmph', 80) / 160.0
                length_scores = 1.0 - (type_trains.get('length_km', 500) / 1000.0).clip(0, 1)
                throughput_scores = speed_scores * length_scores
                
                throughput_by_type[train_type] = {
                    'count': len(type_trains),
                    'mean_throughput': float(throughput_scores.mean()),
                    'std_throughput': float(throughput_scores.std()),
                    'min_throughput': float(throughput_scores.min()),
                    'max_throughput': float(throughput_scores.max())
                }
        
        return throughput_by_type
    
    def _analyze_delay_distribution(self, schedule_df: pd.DataFrame) -> Dict:
        """Analyze delay distribution"""
        
        delay_data = schedule_df.get('dwell_time_min', 10) + schedule_df.get('headway_buffer_min', 5)
        
        return {
            'mean_delay': float(delay_data.mean()),
            'median_delay': float(delay_data.median()),
            'std_delay': float(delay_data.std()),
            'min_delay': float(delay_data.min()),
            'max_delay': float(delay_data.max()),
            'delay_percentiles': {
                '25th': float(delay_data.quantile(0.25)),
                '75th': float(delay_data.quantile(0.75)),
                '90th': float(delay_data.quantile(0.90)),
                '95th': float(delay_data.quantile(0.95))
            }
        }
    
    def _analyze_utilization_balance(self, track_utilization: Dict) -> Dict:
        """Analyze track utilization balance"""
        
        balance_metrics = {}
        
        for track_category, util_data in track_utilization.items():
            if isinstance(util_data, dict) and 'average' in util_data:
                balance_metrics[track_category] = {
                    'utilization_level': 'high' if util_data['average'] > 0.7 else 'medium' if util_data['average'] > 0.3 else 'low',
                    'balance_score': 1.0 - (util_data.get('max', 0) - util_data.get('min', 0)),  # Higher is better
                    'utilization_variance': (util_data.get('max', 0) - util_data.get('min', 0))
                }
        
        return balance_metrics
    
    def _analyze_priority_adherence(self, schedule_df: pd.DataFrame) -> Dict:
        """Analyze how well high priority trains are handled"""
        
        priority_analysis = {}
        
        for priority in sorted(schedule_df['priority'].unique()):
            priority_trains = schedule_df[schedule_df['priority'] == priority]
            
            if len(priority_trains) > 0:
                success_rate = (priority_trains['assignment_score'] > 0).mean()
                avg_confidence = priority_trains[[col for col in priority_trains.columns 
                                                if col.endswith('_confidence')]].mean(axis=1).mean()
                
                priority_analysis[f'priority_{priority}'] = {
                    'count': len(priority_trains),
                    'success_rate': float(success_rate),
                    'average_confidence': float(avg_confidence) if not np.isnan(avg_confidence) else 0.0
                }
        
        return priority_analysis
    
    def generate_comprehensive_report(self, test_df: pd.DataFrame, 
                                    output_path: str = None) -> Dict:
        """Generate comprehensive performance report"""
        
        print("Generating comprehensive performance report...")
        
        # Run predictions and schedule optimization
        schedule_results = self.predictor.predict_optimal_schedule(test_df)
        
        # Analyze prediction accuracy (if ground truth available)
        true_labels = {
            'main_in': 'main_line_IN',
            'main_out': 'main_line_OUT', 
            'loop': 'loop_line'
        }
        
        accuracy_results = self.analyze_prediction_accuracy(test_df, true_labels)
        
        # Analyze constraint compliance
        compliance_results = self.analyze_constraint_compliance(test_df)
        
        # Analyze operational efficiency
        efficiency_results = self.analyze_operational_efficiency(schedule_results)
        
        # Compile comprehensive report
        report = {
            'report_metadata': {
                'generated_at': datetime.now().isoformat(),
                'test_dataset_size': len(test_df),
                'model_path': self.predictor.model_path
            },
            'prediction_accuracy': accuracy_results,
            'constraint_compliance': compliance_results,
            'operational_efficiency': efficiency_results,
            'schedule_optimization': {
                'metrics': schedule_results['metrics'],
                'recommendations': schedule_results['recommendations']
            }
        }
        
        # Save report if path provided
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"Report saved to: {output_path}")
        
        return report


def visualize_results(schedule_results: Dict, save_path: Optional[str] = None):
    """Create visualizations for schedule results"""
    
    schedule_df = schedule_results['schedule']
    metrics = schedule_results['metrics']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Track allocation by train type
    allocation_data = schedule_df.groupby('train_type').agg({
        'predicted_main_out_track': lambda x: (x >= 0).sum(),
        'predicted_loop_track': lambda x: (x >= 0).sum()
    })
    allocation_data.plot(kind='bar', ax=axes[0, 0])
    axes[0, 0].set_title('Track Allocations by Train Type')
    axes[0, 0].set_ylabel('Number of Assignments')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Assignment confidence distribution
    confidence_cols = [col for col in schedule_df.columns if col.endswith('_confidence')]
    if confidence_cols:
        confidence_data = schedule_df[confidence_cols].mean(axis=1)
        axes[0, 1].hist(confidence_data, bins=20, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Assignment Confidence Distribution')
        axes[0, 1].set_xlabel('Confidence Score')
        axes[0, 1].set_ylabel('Frequency')
    
    # 3. Priority vs Assignment Success
    priority_success = schedule_df.groupby('priority')['assignment_score'].apply(lambda x: (x > 0).mean())
    priority_success.plot(kind='bar', ax=axes[0, 2])
    axes[0, 2].set_title('Assignment Success Rate by Priority')
    axes[0, 2].set_ylabel('Success Rate')
    axes[0, 2].set_xlabel('Priority Level')
    
    # 4. Track utilization heatmap
    track_util = metrics.get('track_utilization', {})
    if track_util:
        util_data = []
        track_types = []
        for track_type, util_stats in track_util.items():
            if isinstance(util_stats, dict):
                util_data.append([
                    util_stats.get('min', 0),
                    util_stats.get('average', 0),
                    util_stats.get('max', 0)
                ])
                track_types.append(track_type.replace('_', ' ').title())
        
        if util_data:
            import seaborn as sns
            sns.heatmap(util_data, 
                       xticklabels=['Min', 'Average', 'Max'],
                       yticklabels=track_types,
                       annot=True, fmt='.3f', ax=axes[1, 0])
            axes[1, 0].set_title('Track Utilization Statistics')
    
    # 5. Delay distribution by train type
    delay_data = schedule_df.get('dwell_time_min', 10) + schedule_df.get('headway_buffer_min', 5)
    schedule_df['total_delay'] = delay_data
    
    train_types = schedule_df['train_type'].unique()
    delay_by_type = [schedule_df[schedule_df['train_type'] == tt]['total_delay'].values 
                     for tt in train_types]
    
    axes[1, 1].boxplot(delay_by_type, labels=train_types)
    axes[1, 1].set_title('Delay Distribution by Train Type')
    axes[1, 1].set_ylabel('Total Delay (minutes)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 6. Constraint violations summary
    violation_data = schedule_df.groupby('train_type')['constraint_violations'].agg(['count', 'sum'])
    violation_rate = violation_data['sum'] / violation_data['count']
    violation_rate.plot(kind='bar', ax=axes[1, 2], color='red', alpha=0.7)
    axes[1, 2].set_title('Constraint Violation Rate by Train Type')
    axes[1, 2].set_ylabel('Violation Rate')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


def main():
    """Main function for command line interface"""
    
    parser = argparse.ArgumentParser(description='Predict Track Allocations')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data_path', type=str, help='Path to test data CSV file')
    parser.add_argument('--preprocessor_path', type=str, help='Path to preprocessor pickle file')
    parser.add_argument('--sample_size', type=int, default=1000, help='Size of sample data if no data_path')
    parser.add_argument('--output_dir', type=str, default='./predictions', help='Output directory for results')
    parser.add_argument('--time_horizon', type=int, default=24, help='Time horizon for schedule optimization (hours)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model and create predictor
    print(f"Loading model from: {args.model_path}")
    predictor = TrackAllocationPredictor(args.model_path, args.preprocessor_path)
    
    # Load test data
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading test data from: {args.data_path}")
        test_df = pd.read_csv(args.data_path)
    else:
        print(f"Creating sample test data with {args.sample_size} samples")
        test_df = create_sample_data(args.sample_size)
    
    # Run predictions and optimization
    print("Running schedule optimization...")
    schedule_results = predictor.predict_optimal_schedule(test_df, args.time_horizon)
    
    # Create performance analyzer and generate report
    analyzer = PerformanceAnalyzer(predictor)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(args.output_dir, f"performance_report_{timestamp}.json")
    
    comprehensive_report = analyzer.generate_comprehensive_report(test_df, report_path)
    
    # Save schedule results
    schedule_path = os.path.join(args.output_dir, f"schedule_results_{timestamp}.csv")
    schedule_results['schedule'].to_csv(schedule_path, index=False)
    print(f"Schedule results saved to: {schedule_path}")
    
    # Create visualizations
    viz_path = os.path.join(args.output_dir, f"schedule_visualization_{timestamp}.png")
    visualize_results(schedule_results, viz_path)
    
    # Print summary
    print("\n" + "="*60)
    print("PREDICTION AND EVALUATION SUMMARY")
    print("="*60)
    
    metrics = schedule_results['metrics']
    print(f"Total trains processed: {metrics['total_trains']}")
    print(f"Successful assignments: {metrics['successful_assignments']}")
    print(f"Assignment rate: {metrics['assignment_rate']:.2%}")
    print(f"Average delay: {metrics['average_delay_minutes']:.2f} minutes")
    print(f"Constraint violation rate: {metrics['constraint_violation_rate']:.2%}")
    
    if 'prediction_accuracy' in comprehensive_report:
        acc = comprehensive_report['prediction_accuracy'].get('overall_accuracy', 0)
        print(f"Overall prediction accuracy: {acc:.2%}")
    
    print(f"\nRecommendations:")
    for i, rec in enumerate(schedule_results['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    print(f"\nAll results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()