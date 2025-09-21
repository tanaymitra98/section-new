import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from typing import Tuple, Dict, List, Optional
from weather_integration import WeatherFeatureExtractor, WeatherImpactAnalyzer, generate_sample_weather_data

class TrainDataPreprocessor:
    """
    Preprocessor for train scheduling and track allocation data
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_scaler = MinMaxScaler()
        
        # Track configuration
        self.MAIN_LINE_IN_TRACKS = 4
        self.MAIN_LINE_OUT_TRACKS = 12  # For passenger/express with platforms
        self.LOOP_LINES_TOTAL = 14
        self.LOOP_LINES_PASSENGER = 12  # For passenger/express trains
        self.LOOP_LINES_GOODS = 2       # For goods trains
        
        # Train type priorities (lower number = higher priority)
        self.train_priorities = {
            'express': 1,
            'passenger': 2,
            'goods': 3,
            'freight': 4,
            'local': 5
        }
        
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features like train_type
        """
        df_encoded = df.copy()
        
        # Encode train_type
        if 'train_type' in df.columns:
            le_train_type = LabelEncoder()
            df_encoded['train_type_encoded'] = le_train_type.fit_transform(df['train_type'])
            self.label_encoders['train_type'] = le_train_type
            
            # Add priority based on train type
            df_encoded['train_priority_score'] = df['train_type'].map(self.train_priorities)
            df_encoded['train_priority_score'] = df_encoded['train_priority_score'].fillna(3)  # Default priority
        
        return df_encoded
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from arrival_time
        """
        df_temporal = df.copy()
        
        if 'arrival_time' in df.columns:
            # Convert to datetime if it's not already
            df_temporal['arrival_time'] = pd.to_datetime(df_temporal['arrival_time'])
            
            # Extract temporal features
            df_temporal['hour'] = df_temporal['arrival_time'].dt.hour
            df_temporal['day_of_week'] = df_temporal['arrival_time'].dt.dayofweek
            df_temporal['is_peak_hour'] = ((df_temporal['hour'] >= 7) & (df_temporal['hour'] <= 10)) | \
                                        ((df_temporal['hour'] >= 17) & (df_temporal['hour'] <= 20))
            df_temporal['is_peak_hour'] = df_temporal['is_peak_hour'].astype(int)
            
            # Cyclic encoding for hour and day
            df_temporal['hour_sin'] = np.sin(2 * np.pi * df_temporal['hour'] / 24)
            df_temporal['hour_cos'] = np.cos(2 * np.pi * df_temporal['hour'] / 24)
            df_temporal['day_sin'] = np.sin(2 * np.pi * df_temporal['day_of_week'] / 7)
            df_temporal['day_cos'] = np.cos(2 * np.pi * df_temporal['day_of_week'] / 7)
        
        return df_temporal
    
    def create_operational_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create operational features for track allocation
        """
        df_ops = df.copy()
        
        # Calculate train efficiency metrics
        if all(col in df.columns for col in ['length_km', 'speed_kmph']):
            df_ops['travel_time_hours'] = df_ops['length_km'] / df_ops['speed_kmph']
            df_ops['speed_efficiency'] = df_ops['speed_kmph'] / df_ops['speed_kmph'].max()
        
        # Track occupancy time (dwell + headway buffer)
        if all(col in df.columns for col in ['dwell_time_min', 'headway_buffer_min']):
            df_ops['total_occupancy_time'] = df_ops['dwell_time_min'] + df_ops['headway_buffer_min']
            df_ops['occupancy_efficiency'] = 1 / (df_ops['total_occupancy_time'] + 1)  # +1 to avoid division by zero
        
        # Create binary features for track eligibility
        if 'train_type' in df.columns:
            df_ops['eligible_for_main_out'] = df['train_type'].isin(['express', 'passenger']).astype(int)
            df_ops['eligible_for_loop_passenger'] = df['train_type'].isin(['express', 'passenger', 'local']).astype(int)
            df_ops['eligible_for_loop_goods'] = df['train_type'].isin(['goods', 'freight']).astype(int)
        
        return df_ops
    
    def integrate_weather_features(self, df: pd.DataFrame, 
                                 station_coordinates: Optional[Tuple[float, float]] = None,
                                 weather_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Integrate weather features into train data
        """
        df_weather = df.copy()
        
        if weather_data is not None:
            # Use provided weather data
            df_weather = self._merge_weather_data(df_weather, weather_data)
        elif station_coordinates is not None:
            # Extract weather features using weather API (placeholder for demo)
            print("Weather API integration would be used here with coordinates:", station_coordinates)
            # For demo, generate sample weather features
            df_weather = self._add_sample_weather_features(df_weather)
        else:
            # Generate sample weather features for demonstration
            df_weather = self._add_sample_weather_features(df_weather)
        
        return df_weather
    
    def _merge_weather_data(self, df: pd.DataFrame, weather_data: pd.DataFrame) -> pd.DataFrame:
        """
        Merge weather data with train data based on arrival time
        """
        df_merged = df.copy()
        
        # Ensure arrival_time is datetime
        if 'arrival_time' in df_merged.columns:
            df_merged['arrival_time'] = pd.to_datetime(df_merged['arrival_time'])
            df_merged['arrival_hour'] = df_merged['arrival_time'].dt.floor('h')
        
        # Ensure weather timestamp is datetime
        if 'timestamp' in weather_data.columns:
            weather_data_copy = weather_data.copy()
            weather_data_copy['timestamp'] = pd.to_datetime(weather_data_copy['timestamp'])
            weather_data_copy['weather_hour'] = weather_data_copy['timestamp'].dt.floor('h')
            
            # Merge on hourly basis
            df_merged = df_merged.merge(
                weather_data_copy.drop(['timestamp'], axis=1),
                left_on='arrival_hour',
                right_on='weather_hour',
                how='left'
            ).drop(['arrival_hour', 'weather_hour'], axis=1)
            
            # Fill missing weather data with default values
            weather_columns = [col for col in df_merged.columns if col.startswith('weather_')]
            for col in weather_columns:
                if col in df_merged.columns:
                    df_merged[col] = df_merged[col].fillna(self._get_default_weather_value(col))
        
        return df_merged
    
    def _add_sample_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add sample weather features for demonstration
        """
        df_weather = df.copy()
        n_samples = len(df)
        
        # Generate realistic weather features based on arrival time
        if 'arrival_time' in df.columns:
            df_weather['arrival_time'] = pd.to_datetime(df_weather['arrival_time'])
            
            # Seasonal temperature variation
            day_of_year = df_weather['arrival_time'].dt.dayofyear
            base_temp = 20 + 10 * np.sin(2 * np.pi * (day_of_year - 81) / 365)  # Peak in summer
            
            # Weather features
            df_weather['weather_temperature'] = base_temp + np.random.normal(0, 5, n_samples)
            df_weather['weather_humidity'] = np.random.normal(60, 15, n_samples).clip(20, 100)
            df_weather['weather_precipitation'] = np.random.exponential(0.8, n_samples).clip(0, 30)
            df_weather['weather_wind_speed'] = np.random.gamma(2, 5, n_samples).clip(0, 80)
            df_weather['weather_visibility'] = 10 - np.random.exponential(1, n_samples).clip(0, 8)
            df_weather['weather_pressure'] = np.random.normal(1013, 8, n_samples)
            
            # Weather impact scores based on conditions
            df_weather['weather_speed_impact'] = self._calculate_speed_impact_sample(df_weather)
            df_weather['weather_safety_impact'] = self._calculate_safety_impact_sample(df_weather)
            df_weather['weather_capacity_impact'] = self._calculate_capacity_impact_sample(df_weather)
            df_weather['weather_delay_risk'] = self._calculate_delay_risk_sample(df_weather)
            df_weather['weather_overall_severity'] = (
                df_weather['weather_speed_impact'] +
                df_weather['weather_safety_impact'] +
                df_weather['weather_capacity_impact'] +
                df_weather['weather_delay_risk']
            ) / 4
            
            # Categorical weather features
            weather_conditions = self._assign_weather_conditions(df_weather)
            df_weather['weather_is_clear'] = (weather_conditions == 'Clear').astype(int)
            df_weather['weather_is_cloudy'] = (weather_conditions == 'Clouds').astype(int)
            df_weather['weather_is_rainy'] = (weather_conditions == 'Rain').astype(int)
            df_weather['weather_is_snowy'] = (weather_conditions == 'Snow').astype(int)
            df_weather['weather_is_foggy'] = (weather_conditions == 'Fog').astype(int)
            df_weather['weather_is_stormy'] = (weather_conditions == 'Thunderstorm').astype(int)
            
            # Seasonal and temporal features
            df_weather['weather_season'] = ((df_weather['arrival_time'].dt.month - 1) // 3).astype(int)
            df_weather['weather_is_weekend'] = (df_weather['arrival_time'].dt.weekday >= 5).astype(int)
            df_weather['weather_hour'] = df_weather['arrival_time'].dt.hour
        
        return df_weather
    
    def _calculate_speed_impact_sample(self, df: pd.DataFrame) -> pd.Series:
        """Calculate sample speed impact scores"""
        impact = np.zeros(len(df))
        
        # Temperature impact
        temp = df['weather_temperature']
        impact += np.where(temp < -20, 0.3, 0)
        impact += np.where((temp >= -20) & (temp < 0), 0.1, 0)
        impact += np.where(temp > 45, 0.4, 0)
        impact += np.where((temp > 40) & (temp <= 45), 0.2, 0)
        
        # Precipitation impact
        precip = df['weather_precipitation']
        impact += np.where(precip > 25, 0.5, 0)
        impact += np.where((precip > 15) & (precip <= 25), 0.3, 0)
        impact += np.where((precip > 5) & (precip <= 15), 0.1, 0)
        
        # Wind impact
        wind = df['weather_wind_speed']
        impact += np.where(wind > 80, 0.4, 0)
        impact += np.where((wind > 50) & (wind <= 80), 0.2, 0)
        
        # Visibility impact
        visibility = df['weather_visibility']
        impact += np.where(visibility < 0.5, 0.3, 0)
        impact += np.where((visibility >= 0.5) & (visibility < 1), 0.2, 0)
        impact += np.where((visibility >= 1) & (visibility < 2), 0.1, 0)
        
        return np.minimum(impact, 1.0)
    
    def _calculate_safety_impact_sample(self, df: pd.DataFrame) -> pd.Series:
        """Calculate sample safety impact scores"""
        impact = np.zeros(len(df))
        
        # Visibility impact
        visibility = df['weather_visibility']
        impact += np.where(visibility < 1, 0.4, 0)
        impact += np.where((visibility >= 1) & (visibility < 2), 0.2, 0)
        
        # Wind impact
        wind = df['weather_wind_speed']
        impact += np.where(wind > 50, 0.3, 0)
        
        # Precipitation impact
        precip = df['weather_precipitation']
        impact += np.where(precip > 15, 0.3, 0)
        
        return np.minimum(impact, 1.0)
    
    def _calculate_capacity_impact_sample(self, df: pd.DataFrame) -> pd.Series:
        """Calculate sample capacity impact scores"""
        impact = np.zeros(len(df))
        
        # Weather conditions that reduce capacity
        precip = df['weather_precipitation']
        visibility = df['weather_visibility']
        wind = df['weather_wind_speed']
        temp = df['weather_temperature']
        
        impact += np.where(precip > 5, 0.2, 0)
        impact += np.where(visibility < 2, 0.3, 0)
        impact += np.where(wind > 50, 0.2, 0)
        impact += np.where((temp < -20) | (temp > 45), 0.2, 0)
        
        return np.minimum(impact, 1.0)
    
    def _calculate_delay_risk_sample(self, df: pd.DataFrame) -> pd.Series:
        """Calculate sample delay risk scores"""
        impact = np.zeros(len(df))
        
        # High delay risk conditions
        precip = df['weather_precipitation']
        visibility = df['weather_visibility']
        wind = df['weather_wind_speed']
        
        impact += np.where(precip > 15, 0.3, 0)
        impact += np.where((precip > 5) & (precip <= 15), 0.1, 0)
        impact += np.where(visibility < 1, 0.3, 0)
        impact += np.where(wind > 80, 0.4, 0)
        
        return np.minimum(impact, 1.0)
    
    def _assign_weather_conditions(self, df: pd.DataFrame) -> pd.Series:
        """Assign weather condition categories based on meteorological data"""
        conditions = ['Clear'] * len(df)
        
        for i in range(len(df)):
            precip = df.iloc[i]['weather_precipitation']
            temp = df.iloc[i]['weather_temperature']
            visibility = df.iloc[i]['weather_visibility']
            wind = df.iloc[i]['weather_wind_speed']
            
            if precip > 5:
                if temp < 2:
                    conditions[i] = 'Snow'
                else:
                    conditions[i] = 'Rain'
            elif visibility < 2:
                conditions[i] = 'Fog'
            elif wind > 50:
                conditions[i] = 'Thunderstorm'
            elif np.random.random() > 0.7:
                conditions[i] = 'Clouds'
        
        return pd.Series(conditions)
    
    def _get_default_weather_value(self, column: str) -> float:
        """Get default value for weather columns"""
        defaults = {
            'weather_temperature': 20.0,
            'weather_humidity': 60.0,
            'weather_precipitation': 0.0,
            'weather_wind_speed': 10.0,
            'weather_visibility': 10.0,
            'weather_pressure': 1013.25,
            'weather_speed_impact': 0.0,
            'weather_safety_impact': 0.0,
            'weather_capacity_impact': 0.0,
            'weather_delay_risk': 0.0,
            'weather_overall_severity': 0.0,
            'weather_season': 0,
            'weather_hour': 12
        }
        return defaults.get(column, 0.0)
    
    def create_target_variables(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create target variables for track allocation
        """
        df_targets = df.copy()
        
        # Create one-hot encoded targets for each track type
        if 'main_line_IN' in df.columns:
            # Main line IN (4 tracks: 0, 1, 2, 3)
            df_targets['target_main_in_track'] = df['main_line_IN'].fillna(-1).astype(int)
            
        if 'main_line_OUT' in df.columns:
            # Main line OUT (12 tracks: 0-11)
            df_targets['target_main_out_track'] = df['main_line_OUT'].fillna(-1).astype(int)
            
        if 'loop_line' in df.columns:
            # Loop lines (14 tracks: 0-13, where 0-11 are passenger, 12-13 are goods)
            df_targets['target_loop_track'] = df['loop_line'].fillna(-1).astype(int)
        
        return df_targets
    
    def normalize_features(self, df: pd.DataFrame, feature_columns: List[str], fit: bool = True) -> pd.DataFrame:
        """
        Normalize numerical features
        """
        df_normalized = df.copy()
        
        if fit:
            df_normalized[feature_columns] = self.scaler.fit_transform(df[feature_columns])
        else:
            df_normalized[feature_columns] = self.scaler.transform(df[feature_columns])
            
        return df_normalized
    
    def prepare_features_and_targets(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Prepare final feature matrix and target dictionaries
        """
        # Select feature columns (excluding target columns)
        feature_columns = [
            'train_type_encoded', 'train_priority_score', 'priority',
            'dwell_time_min', 'length_km', 'speed_kmph', 'headway_buffer_min',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_peak_hour',
            'travel_time_hours', 'speed_efficiency', 'total_occupancy_time', 
            'occupancy_efficiency', 'eligible_for_main_out', 
            'eligible_for_loop_passenger', 'eligible_for_loop_goods'
        ]
        
        # Add weather features if available
        weather_feature_columns = [
            'weather_temperature', 'weather_humidity', 'weather_precipitation',
            'weather_wind_speed', 'weather_visibility', 'weather_pressure',
            'weather_speed_impact', 'weather_safety_impact', 'weather_capacity_impact',
            'weather_delay_risk', 'weather_overall_severity',
            'weather_is_clear', 'weather_is_cloudy', 'weather_is_rainy',
            'weather_is_snowy', 'weather_is_foggy', 'weather_is_stormy',
            'weather_season', 'weather_is_weekend', 'weather_hour'
        ]
        
        # Only add weather features that exist in the dataframe
        available_weather_features = [col for col in weather_feature_columns if col in df.columns]
        feature_columns.extend(available_weather_features)
        
        # Filter columns that exist in dataframe
        available_features = [col for col in feature_columns if col in df.columns]
        X = df[available_features].values
        
        # Prepare targets
        targets = {}
        if 'target_main_in_track' in df.columns:
            targets['main_in'] = tf.keras.utils.to_categorical(
                df['target_main_in_track'].fillna(-1) + 1,  # +1 to handle -1 (no assignment)
                num_classes=self.MAIN_LINE_IN_TRACKS + 1
            )
        
        if 'target_main_out_track' in df.columns:
            targets['main_out'] = tf.keras.utils.to_categorical(
                df['target_main_out_track'].fillna(-1) + 1,
                num_classes=self.MAIN_LINE_OUT_TRACKS + 1
            )
            
        if 'target_loop_track' in df.columns:
            targets['loop'] = tf.keras.utils.to_categorical(
                df['target_loop_track'].fillna(-1) + 1,
                num_classes=self.LOOP_LINES_TOTAL + 1
            )
        
        return X, targets
    
    def preprocess_data(self, df: pd.DataFrame, fit: bool = True, 
                       include_weather: bool = True,
                       station_coordinates: Optional[Tuple[float, float]] = None,
                       weather_data: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Complete preprocessing pipeline
        """
        # Step 1: Encode categorical features
        df_processed = self.encode_categorical_features(df)
        
        # Step 2: Create temporal features
        df_processed = self.create_temporal_features(df_processed)
        
        # Step 3: Create operational features
        df_processed = self.create_operational_features(df_processed)
        
        # Step 4: Integrate weather features (new)
        if include_weather:
            df_processed = self.integrate_weather_features(
                df_processed, station_coordinates, weather_data
            )
        
        # Step 5: Create target variables
        df_processed = self.create_target_variables(df_processed)
        
        # Step 6: Normalize numerical features
        numerical_columns = [
            'priority', 'dwell_time_min', 'length_km', 'speed_kmph', 'headway_buffer_min'
        ]
        
        # Add weather numerical columns if weather features are included
        if include_weather:
            weather_numerical = [
                'weather_temperature', 'weather_humidity', 'weather_precipitation',
                'weather_wind_speed', 'weather_visibility', 'weather_pressure',
                'weather_speed_impact', 'weather_safety_impact', 'weather_capacity_impact',
                'weather_delay_risk', 'weather_overall_severity'
            ]
            numerical_columns.extend(weather_numerical)
        
        available_numerical = [col for col in numerical_columns if col in df_processed.columns]
        if available_numerical:
            df_processed = self.normalize_features(df_processed, available_numerical, fit=fit)
        
        # Step 7: Prepare final features and targets
        X, targets = self.prepare_features_and_targets(df_processed)
        
        return X, targets
    
    def split_data(self, X: np.ndarray, targets: Dict[str, np.ndarray], 
                   test_size: float = 0.2, val_size: float = 0.1) -> Tuple:
        """
        Split data into train, validation, and test sets
        """
        if not targets:
            # If no targets, just split X
            X_temp, X_test = train_test_split(X, test_size=test_size, random_state=42)
            val_size_adjusted = val_size / (1 - test_size)
            X_train, X_val = train_test_split(X_temp, test_size=val_size_adjusted, random_state=42)
            return X_train, X_val, X_test, {}, {}, {}
        
        # Create indices for splitting
        indices = np.arange(X.shape[0])
        indices_temp, indices_test = train_test_split(indices, test_size=test_size, random_state=42)
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        indices_train, indices_val = train_test_split(indices_temp, test_size=val_size_adjusted, random_state=42)
        
        # Split X using indices
        X_train = X[indices_train]
        X_val = X[indices_val]
        X_test = X[indices_test]
        
        # Split targets using indices
        targets_train = {}
        targets_val = {}
        targets_test = {}
        
        for key, target_array in targets.items():
            if len(target_array) == len(X):  # Only split if target has same length as X
                targets_train[key] = target_array[indices_train]
                targets_val[key] = target_array[indices_val]
                targets_test[key] = target_array[indices_test]
            else:
                print(f"Warning: Skipping target '{key}' due to size mismatch: {len(target_array)} vs {len(X)}")
        
        return X_train, X_val, X_test, targets_train, targets_val, targets_test

# Example usage function
def load_and_preprocess_data(file_path: str = None, sample_data: pd.DataFrame = None,
                            include_weather: bool = True,
                            station_coordinates: Optional[Tuple[float, float]] = None,
                            weather_data: Optional[pd.DataFrame] = None):
    """
    Load and preprocess train data
    """
    if file_path:
        df = pd.read_csv(file_path)
    elif sample_data is not None:
        df = sample_data.copy()
    else:
        # Create sample data for demonstration
        np.random.seed(42)
        n_samples = 1000
        
        df = pd.DataFrame({
            'train_id': range(n_samples),
            'arrival_time': pd.date_range('2024-01-01', periods=n_samples, freq='15min'),
            'train_type': np.random.choice(['express', 'passenger', 'goods', 'freight', 'local'], n_samples),
            'priority': np.random.randint(1, 6, n_samples),
            'dwell_time_min': np.random.normal(10, 3, n_samples).clip(5, 30),
            'length_km': np.random.normal(500, 200, n_samples).clip(100, 1000),
            'speed_kmph': np.random.normal(80, 20, n_samples).clip(40, 160),
            'headway_buffer_min': np.random.normal(5, 2, n_samples).clip(2, 15),
            'main_line_IN': np.random.choice(range(4), n_samples),
            'main_line_OUT': np.random.choice(range(12), n_samples),
            'loop_line': np.random.choice(range(14), n_samples)
        })
    
    # Initialize preprocessor
    preprocessor = TrainDataPreprocessor()
    
    # Preprocess data (including weather if enabled)
    X, targets = preprocessor.preprocess_data(
        df, 
        include_weather=include_weather,
        station_coordinates=station_coordinates,
        weather_data=weather_data
    )
    
    # Split data
    X_train, X_val, X_test, targets_train, targets_val, targets_test = preprocessor.split_data(X, targets)
    
    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'targets_train': targets_train, 'targets_val': targets_val, 'targets_test': targets_test,
        'preprocessor': preprocessor,
        'feature_shape': X_train.shape[1]
    }

if __name__ == "__main__":
    # Test the preprocessing pipeline
    data = load_and_preprocess_data()
    print("Data preprocessing completed successfully!")
    print(f"Feature shape: {data['X_train'].shape}")
    print(f"Available targets: {list(data['targets_train'].keys())}")
    for target_name, target_data in data['targets_train'].items():
        print(f"{target_name} shape: {target_data.shape}")