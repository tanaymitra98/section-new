# src/utils.py - Utility functions

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging
from typing import Dict, List, Tuple, Optional
from config import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

def preprocess_train_data(df: pd.DataFrame, 
                         train_type_encoder: Optional[LabelEncoder] = None,
                         fit_encoder: bool = True) -> Tuple[pd.DataFrame, LabelEncoder]:
    """
    Preprocess train data with feature engineering
    
    Args:
        df: Raw train dataframe
        train_type_encoder: Existing encoder (for prediction)
        fit_encoder: Whether to fit the encoder
    
    Returns:
        Processed dataframe and encoder
    """
    logger.info("Starting data preprocessing...")
    df_processed = df.copy()
    
    # Initialize or use existing encoder
    if train_type_encoder is None:
        train_type_encoder = LabelEncoder()
    
    # Encode train type
    if fit_encoder:
        df_processed['train_type_encoded'] = train_type_encoder.fit_transform(df_processed['train_type'])
    else:
        df_processed['train_type_encoded'] = train_type_encoder.transform(df_processed['train_type'])
    
    # Time-based features
    df_processed['hour_of_day'] = df_processed['arrival_time'] // 60
    df_processed['minute_of_hour'] = df_processed['arrival_time'] % 60
    
    # Peak hour identification
    df_processed['is_morning_peak'] = (df_processed['hour_of_day'] >= 6) & (df_processed['hour_of_day'] < 10)
    df_processed['is_evening_peak'] = (df_processed['hour_of_day'] >= 17) & (df_processed['hour_of_day'] < 21)
    df_processed['is_peak_hour'] = df_processed['is_morning_peak'] | df_processed['is_evening_peak']
    df_processed['is_daytime'] = (df_processed['hour_of_day'] >= 6) & (df_processed['hour_of_day'] < 22)
    
    # Operational efficiency features
    df_processed['total_occupancy_time'] = df_processed['dwell_time_min'] + df_processed['headway_buffer_min']
    df_processed['speed_efficiency'] = df_processed['speed_kmph'] / df_processed['total_occupancy_time']
    df_processed['length_efficiency'] = 1 / df_processed['length_km']
    df_processed['priority_weight'] = 6 - df_processed['priority']
    
    # Congestion risk indicators
    df_processed['congestion_risk'] = (
        df_processed['is_peak_hour'].astype(int) + 
        (df_processed['priority'] > 2).astype(int) + 
        (df_processed['dwell_time_min'] > 10).astype(int)
    )
    
    # Throughput optimization score
    df_processed['throughput_score'] = (
        df_processed['speed_efficiency'] * 
        df_processed['priority_weight'] * 
        df_processed['length_efficiency']
    )
    
    logger.info("Data preprocessing completed successfully")
    return df_processed, train_type_encoder

def prepare_training_data(df_processed: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data for model training
    
    Args:
        df_processed: Preprocessed dataframe
    
    Returns:
        Features (X) and targets (y_main_in, y_loop, y_main_out)
    """
    logger.info("Preparing training data...")
    
    # Select features
    X = df_processed[FEATURE_COLUMNS].values
    
    # Prepare targets (convert to 0-indexed for neural network)
    y_main_in = df_processed['main_line_IN'].values - 1
    y_loop = df_processed['loop_line'].values - 1
    y_main_out = df_processed['main_line_OUT'].values - 1
    
    logger.info(f"Training data prepared - Features: {X.shape}, Targets: {y_main_in.shape}")
    return X, y_main_in, y_loop, y_main_out

def calculate_throughput_metrics(df: pd.DataFrame) -> Dict:
    """Calculate comprehensive throughput and performance metrics"""
    
    logger.info("Calculating throughput metrics...")
    
    # Time-based analysis (30-minute windows)
    df['time_window'] = df['arrival_time'] // 30
    throughput_per_window = df.groupby('time_window').size()
    
    # Peak vs off-peak analysis
    peak_trains = df[df['is_peak_hour'] == True] if 'is_peak_hour' in df.columns else pd.DataFrame()
    off_peak_trains = df[df['is_peak_hour'] == False] if 'is_peak_hour' in df.columns else df
    
    # Track utilization
    track_utilization = {}
    for track_type in ['main_line_IN', 'loop_line', 'main_line_OUT']:
        if track_type in df.columns:
            utilization = df[track_type].value_counts().sort_index()
            track_utilization[track_type] = {
                'usage_count': utilization.to_dict(),
                'balance_score': 1 - (utilization.std() / utilization.mean()) if utilization.mean() > 0 else 0
            }
    
    # Delay risk indicators
    high_dwell_trains = df[df['dwell_time_min'] > 15] if 'dwell_time_min' in df.columns else pd.DataFrame()
    congested_windows = throughput_per_window[throughput_per_window > throughput_per_window.quantile(0.9)]
    
    metrics = {
        'throughput_stats': {
            'mean_trains_per_window': throughput_per_window.mean(),
            'max_trains_per_window': throughput_per_window.max(),
            'min_trains_per_window': throughput_per_window.min(),
            'std_trains_per_window': throughput_per_window.std()
        },
        'peak_analysis': {
            'peak_trains_count': len(peak_trains),
            'off_peak_trains_count': len(off_peak_trains),
            'peak_percentage': (len(peak_trains) / len(df)) * 100 if len(df) > 0 else 0,
            'peak_avg_dwell': peak_trains['dwell_time_min'].mean() if len(peak_trains) > 0 and 'dwell_time_min' in peak_trains.columns else 0,
            'off_peak_avg_dwell': off_peak_trains['dwell_time_min'].mean() if len(off_peak_trains) > 0 and 'dwell_time_min' in off_peak_trains.columns else 0
        },
        'track_utilization': track_utilization,
        'delay_risk': {
            'high_dwell_trains_count': len(high_dwell_trains),
            'high_dwell_percentage': (len(high_dwell_trains) / len(df)) * 100 if len(df) > 0 else 0,
            'congested_windows_count': len(congested_windows),
            'avg_congestion_risk': df['congestion_risk'].mean() if 'congestion_risk' in df.columns else 0
        }
    }
    
    logger.info("Throughput metrics calculated successfully")
    return metrics

def plot_dataset_analysis(df: pd.DataFrame, save_plots: bool = True):
    """Create comprehensive visualization of the dataset"""
    
    logger.info("Creating dataset visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Train type distribution
    plt.subplot(3, 4, 1)
    train_type_counts = df['train_type'].value_counts()
    plt.pie(train_type_counts.values, labels=train_type_counts.index, autopct='%1.1f%%')
    plt.title('Train Type Distribution')
    
    # 2. Hourly traffic distribution
    plt.subplot(3, 4, 2)
    if 'hour_of_day' in df.columns:
        hourly_traffic = df.groupby('hour_of_day').size()
        plt.bar(hourly_traffic.index, hourly_traffic.values, color='steelblue', alpha=0.7)
        plt.title('Hourly Train Distribution')
        plt.xlabel('Hour of Day')
        plt.ylabel('Number of Trains')
        plt.xticks(range(0, 24, 2))
    
    # 3. Dwell time distribution by train type
    plt.subplot(3, 4, 3)
    if 'dwell_time_min' in df.columns:
        sns.boxplot(data=df, x='train_type', y='dwell_time_min')
        plt.title('Dwell Time by Train Type')
        plt.xticks(rotation=45)
    
    # 4. Speed distribution by train type
    plt.subplot(3, 4, 4)
    if 'speed_kmph' in df.columns:
        sns.boxplot(data=df, x='train_type', y='speed_kmph')
        plt.title('Speed by Train Type')
        plt.xticks(rotation=45)
    
    # 5-7. Track utilization charts
    track_types = ['main_line_IN', 'loop_line', 'main_line_OUT']
    colors = ['skyblue', 'lightgreen', 'lightcoral']
    
    for i, (track_type, color) in enumerate(zip(track_types, colors)):
        plt.subplot(3, 4, 5 + i)
        if track_type in df.columns:
            track_counts = df[track_type].value_counts().sort_index()
            plt.bar(track_counts.index, track_counts.values, color=color, alpha=0.8)
            plt.title(f'{track_type.replace("_", " ").title()} Utilization')
            plt.xlabel('Track Number')
            plt.ylabel('Usage Count')
            
            # Special marking for loop line (passenger vs goods)
            if track_type == 'loop_line':
                plt.axvline(x=12.5, color='red', linestyle='--', alpha=0.7, 
                           label='Passenger/Goods Boundary')
                plt.legend()
    
    # 8. Priority distribution
    plt.subplot(3, 4, 8)
    priority_counts = df['priority'].value_counts().sort_index()
    plt.bar(priority_counts.index, priority_counts.values, color='orange', alpha=0.7)
    plt.title('Priority Distribution')
    plt.xlabel('Priority Level')
    plt.ylabel('Number of Trains')
    
    # 9. Length vs Speed scatter
    plt.subplot(3, 4, 9)
    if 'length_km' in df.columns and 'speed_kmph' in df.columns:
        scatter = plt.scatter(df['length_km'], df['speed_kmph'], 
                            c=df['priority'], cmap='viridis', alpha=0.6)
        plt.colorbar(scatter, label='Priority')
        plt.title('Train Length vs Speed')
        plt.xlabel('Length (km)')
        plt.ylabel('Speed (km/h)')
    
    # 10. Peak hour analysis
    plt.subplot(3, 4, 10)
    if 'is_peak_hour' in df.columns:
        peak_counts = df['is_peak_hour'].value_counts()
        labels = ['Off-Peak', 'Peak'] if False in peak_counts.index else ['Peak']
        plt.pie(peak_counts.values, labels=labels, autopct='%1.1f%%')
        plt.title('Peak vs Off-Peak Distribution')
    
    # 11. Efficiency score distribution
    plt.subplot(3, 4, 11)
    if 'throughput_score' in df.columns:
        plt.hist(df['throughput_score'], bins=30, color='purple', alpha=0.7)
        plt.title('Throughput Score Distribution')
        plt.xlabel('Throughput Score')
        plt.ylabel('Frequency')
    
    # 12. Congestion risk by hour
    plt.subplot(3, 4, 12)
    if 'congestion_risk' in df.columns and 'hour_of_day' in df.columns:
        hourly_risk = df.groupby('hour_of_day')['congestion_risk'].mean()
        plt.plot(hourly_risk.index, hourly_risk.values, marker='o', color='red')
        plt.title('Average Congestion Risk by Hour')
        plt.xlabel('Hour of Day')
        plt.ylabel('Average Risk Score')
        plt.xticks(range(0, 24, 2))
    
    plt.tight_layout()
    
    if save_plots:
        from config import LOGS_DIR
        plot_path = LOGS_DIR / "dataset_analysis.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plots saved to: {plot_path}")
    
    plt.show()
    logger.info("Dataset visualization completed")

def validate_data_quality(df: pd.DataFrame) -> Dict:
    """Validate data quality and return quality metrics"""
    
    logger.info("Validating data quality...")
    
    quality_report = {
        'total_records': len(df),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict(),
        'value_ranges': {},
        'business_rule_violations': []
    }
    
    # Check value ranges
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        quality_report['value_ranges'][col] = {
            'min': df[col].min(),
            'max': df[col].max(),
            'mean': df[col].mean(),
            'std': df[col].std()
        }
    
    # Business rule validations
    if 'arrival_time' in df.columns:
        invalid_times = df[(df['arrival_time'] < 0) | (df['arrival_time'] >= 1440)]
        if len(invalid_times) > 0:
            quality_report['business_rule_violations'].append(
                f"Invalid arrival times: {len(invalid_times)} records"
            )
    
    if 'main_line_IN' in df.columns:
        invalid_main_in = df[(df['main_line_IN'] < 1) | (df['main_line_IN'] > 4)]
        if len(invalid_main_in) > 0:
            quality_report['business_rule_violations'].append(
                f"Invalid mainline IN tracks: {len(invalid_main_in)} records"
            )
    
    if 'loop_line' in df.columns:
        invalid_loop = df[(df['loop_line'] < 1) | (df['loop_line'] > 14)]
        if len(invalid_loop) > 0:
            quality_report['business_rule_violations'].append(
                f"Invalid loop tracks: {len(invalid_loop)} records"
            )
    
    if 'main_line_OUT' in df.columns:
        invalid_main_out = df[(df['main_line_OUT'] < 1) | (df['main_line_OUT'] > 12)]
        if len(invalid_main_out) > 0:
            quality_report['business_rule_violations'].append(
                f"Invalid mainline OUT tracks: {len(invalid_main_out)} records"
            )
    
    # Check goods train platform allocation
    if all(col in df.columns for col in ['train_type', 'loop_line']):
        goods_trains = df[df['train_type'].isin(['GOODS', 'FREIGHT', 'MAINTENANCE'])]
        incorrect_goods_allocation = goods_trains[goods_trains['loop_line'] <= 12]
        if len(incorrect_goods_allocation) > 0:
            quality_report['business_rule_violations'].append(
                f"Goods trains on passenger platforms: {len(incorrect_goods_allocation)} records"
            )
    
    logger.info(f"Data quality validation completed. Found {len(quality_report['business_rule_violations'])} violations")
    return quality_report

def print_quality_report(quality_report: Dict):
    """Print formatted data quality report"""
    
    print("\n" + "="*60)
    print("DATA QUALITY REPORT")
    print("="*60)
    
    print(f"Total Records: {quality_report['total_records']:,}")
    print(f"Duplicate Records: {quality_report['duplicates']}")
    
    # Missing values
    missing_values = {k: v for k, v in quality_report['missing_values'].items() if v > 0}
    if missing_values:
        print(f"\nMissing Values:")
        for col, count in missing_values.items():
            print(f"  {col}: {count}")
    else:
        print(f"\n✅ No missing values found")
    
    # Business rule violations
    if quality_report['business_rule_violations']:
        print(f"\n❌ Business Rule Violations:")
        for violation in quality_report['business_rule_violations']:
            print(f"  - {violation}")
    else:
        print(f"\n✅ No business rule violations found")
    
    # Value ranges for key columns
    print(f"\nKey Statistics:")
    key_columns = ['dwell_time_min', 'speed_kmph', 'length_km']
    for col in key_columns:
        if col in quality_report['value_ranges']:
            stats = quality_report['value_ranges'][col]
            print(f"  {col}:")
            print(f"    Range: {stats['min']:.2f} - {stats['max']:.2f}")
            print(f"    Mean: {stats['mean']:.2f} ± {stats['std']:.2f}")

def save_processed_data(df: pd.DataFrame, filepath: str = None):
    """Save processed dataset with metadata"""
    
    if filepath is None:
        from config import FilePaths
        filepath = FilePaths.PROCESSED_DATASET
    
    # Save data
    df.to_csv(filepath, index=False)
    
    # Save metadata
    metadata = {
        'creation_timestamp': pd.Timestamp.now().isoformat(),
        'total_records': len(df),
        'columns': list(df.columns),
        'train_types': df['train_type'].value_counts().to_dict() if 'train_type' in df.columns else {},
        'data_quality': validate_data_quality(df)
    }
    
    metadata_path = str(filepath).replace('.csv', '_metadata.json')
    import json
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    logger.info(f"Processed data saved to: {filepath}")
    logger.info(f"Metadata saved to: {metadata_path}")

def load_processed_data(filepath: str = None) -> pd.DataFrame:
    """Load processed dataset"""
    
    if filepath is None:
        from config import FilePaths
        filepath = FilePaths.PROCESSED_DATASET
    
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Processed data loaded from: {filepath}")
        return df
    except FileNotFoundError:
        logger.error(f"Processed data file not found: {filepath}")
        raise
    except Exception as e:
        logger.error(f"Error loading processed data: {str(e)}")
        raise

def format_time_display(minutes: int) -> str:
    """Convert minutes from midnight to HH:MM format"""
    hours = minutes // 60
    mins = minutes % 60
    return f"{hours:02d}:{mins:02d}"

def calculate_model_performance_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                      track_type: str) -> Dict:
    """Calculate detailed performance metrics for track allocation"""
    
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)
    
    # Track utilization balance
    unique, counts = np.unique(y_pred, return_counts=True)
    utilization_balance = 1 - (np.std(counts) / np.mean(counts)) if len(counts) > 1 else 1.0
    
    metrics = {
        'track_type': track_type,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'utilization_balance': utilization_balance,
        'confusion_matrix': cm.tolist(),
        'per_class_support': support.tolist()
    }
    
    return metrics