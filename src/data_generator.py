# src/data_generator.py - Data generation module

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple
from config import SystemConfig, ModelConfig, FilePaths

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrainDataGenerator:
    """Generate realistic train scheduling datasets"""
    
    def __init__(self):
        self.config = SystemConfig()
        self.model_config = ModelConfig()
        
    def generate_realistic_dataset(self, n_samples: int = None) -> pd.DataFrame:
        """Generate realistic train scheduling dataset"""
        
        if n_samples is None:
            n_samples = self.model_config.N_SAMPLES
            
        logger.info(f"Generating {n_samples:,} realistic train samples...")
        np.random.seed(self.model_config.RANDOM_STATE)
        
        data = []
        
        # Progress tracking
        checkpoint = n_samples // 10
        
        for i in range(n_samples):
            if i % checkpoint == 0:
                logger.info(f"Generated {i:,}/{n_samples:,} samples ({(i/n_samples)*100:.1f}%)")
            
            # Generate train data
            train_record = self._generate_single_train(i)
            data.append(train_record)
        
        df = pd.DataFrame(data)
        logger.info(f"Dataset generation completed! Shape: {df.shape}")
        
        # Save raw data
        df.to_csv(FilePaths.RAW_DATASET, index=False)
        logger.info(f"Raw dataset saved to: {FilePaths.RAW_DATASET}")
        
        return df
    
    def _generate_single_train(self, train_idx: int) -> Dict:
        """Generate a single train record"""
        
        # Train ID
        train_id = f"T{train_idx:06d}"
        
        # Train type with realistic distribution
        train_type = np.random.choice(
            list(self.config.TRAIN_TYPE_DISTRIBUTION.keys()),
            p=list(self.config.TRAIN_TYPE_DISTRIBUTION.values())
        )
        
        # Arrival time with peak hour distribution
        hour = np.random.choice(24, p=self._get_hourly_distribution())
        minute = np.random.randint(0, 60)
        arrival_time = hour * 60 + minute
        
        # Priority from train type
        priority = self.config.TRAIN_PRIORITIES[train_type]
        
        # Generate realistic characteristics based on train type
        characteristics = self._get_train_characteristics(train_type)
        
        # Intelligent track allocation
        track_allocation = self._generate_track_allocation(train_type, priority, hour, characteristics)
        
        return {
            'train_id': train_id,
            'arrival_time': arrival_time,
            'train_type': train_type,
            'priority': priority,
            'dwell_time_min': round(characteristics['dwell_time'], 2),
            'length_km': round(characteristics['length'], 3),
            'speed_kmph': round(characteristics['speed'], 1),
            'headway_buffer_min': round(characteristics['headway'], 1),
            'main_line_IN': track_allocation['main_in'],
            'loop_line': track_allocation['loop'],
            'main_line_OUT': track_allocation['main_out']
        }
    
    def _get_hourly_distribution(self) -> np.ndarray:
        """Get realistic hourly train distribution"""
        # Base probability for all hours
        hourly_weights = np.ones(24) * 0.02
        
        # Morning peak (6-10 AM) - higher traffic
        hourly_weights[6:10] = 0.08
        
        # Evening peak (5-9 PM) - higher traffic
        hourly_weights[17:21] = 0.08
        
        # Daytime (10 AM - 5 PM) - moderate traffic
        hourly_weights[10:17] = 0.05
        
        # Late night (11 PM - 5 AM) - lower traffic
        hourly_weights[23:24] = 0.01
        hourly_weights[0:6] = 0.01
        
        # Normalize
        return hourly_weights / hourly_weights.sum()
    
    def _get_train_characteristics(self, train_type: str) -> Dict:
        """Get realistic train characteristics based on type"""
        
        if train_type == 'EXPRESS':
            return {
                'dwell_time': max(1, np.random.normal(3, 1)),
                'length': max(0.1, np.random.normal(0.30, 0.05)),
                'speed': max(20, np.random.normal(90, 10)),
                'headway': max(1, np.random.normal(4, 1))
            }
        
        elif train_type == 'PASSENGER':
            return {
                'dwell_time': max(1, np.random.normal(5, 1.5)),
                'length': max(0.1, np.random.normal(0.25, 0.04)),
                'speed': max(20, np.random.normal(75, 10)),
                'headway': max(1, np.random.normal(3, 0.5))
            }
        
        else:  # GOODS, FREIGHT, MAINTENANCE
            return {
                'dwell_time': max(1, min(60, np.random.normal(20, 8))),
                'length': max(0.1, min(2.0, np.random.normal(1.0, 0.3))),
                'speed': max(20, min(80, np.random.normal(45, 8))),
                'headway': max(1, np.random.normal(5, 1))
            }
    
    def _generate_track_allocation(self, train_type: str, priority: int, 
                                 hour: int, characteristics: Dict) -> Dict:
        """Generate intelligent track allocation"""
        
        # Mainline IN allocation
        main_in = self._allocate_mainline_in(train_type, priority, hour)
        
        # Loop/Platform allocation
        loop = self._allocate_loop_line(train_type, priority)
        
        # Mainline OUT allocation
        main_out = self._allocate_mainline_out(train_type, priority, characteristics['dwell_time'])
        
        return {
            'main_in': main_in,
            'loop': loop,
            'main_out': main_out
        }
    
    def _allocate_mainline_in(self, train_type: str, priority: int, hour: int) -> int:
        """Allocate mainline IN track"""
        
        if train_type in ['EXPRESS', 'PASSENGER']:
            # High priority or peak hours get tracks 1-2
            if priority == 1 or (6 <= hour <= 10) or (17 <= hour <= 21):
                return np.random.choice([1, 2], p=[0.7, 0.3])
            else:
                return np.random.choice([1, 2, 3], p=[0.4, 0.3, 0.3])
        else:  # GOODS, FREIGHT, MAINTENANCE
            return np.random.choice([3, 4], p=[0.6, 0.4])
    
    def _allocate_loop_line(self, train_type: str, priority: int) -> int:
        """Allocate loop/platform track"""
        
        if train_type in ['EXPRESS', 'PASSENGER']:
            if train_type == 'EXPRESS':
                # Express trains prefer premium platforms 1-4
                return np.random.choice(range(1, 5), p=[0.4, 0.3, 0.2, 0.1])
            else:  # PASSENGER
                # Regular passengers use all passenger platforms 1-12
                return np.random.randint(1, 13)
        else:  # GOODS, FREIGHT, MAINTENANCE
            # Goods trains use dedicated tracks 13-14
            return np.random.choice([13, 14], p=[0.6, 0.4])
    
    def _allocate_mainline_out(self, train_type: str, priority: int, dwell_time: float) -> int:
        """Allocate mainline OUT track"""
        
        if train_type == 'EXPRESS':
            # Express trains get priority exit tracks 1-3
            return np.random.choice(range(1, 4), p=[0.5, 0.3, 0.2])
        
        elif train_type == 'PASSENGER':
            # Passenger trains based on dwell time
            if dwell_time < 4:  # Quick turnaround
                return np.random.choice(range(2, 6))
            else:
                return np.random.choice(range(4, 9))
        
        else:  # GOODS, FREIGHT, MAINTENANCE
            # Cargo trains use tracks 9-12
            return np.random.choice(range(9, 13))
    
    def get_dataset_statistics(self, df: pd.DataFrame) -> Dict:
        """Get comprehensive dataset statistics"""
        
        stats = {
            'total_samples': len(df),
            'train_types': df['train_type'].value_counts().to_dict(),
            'priority_distribution': df['priority'].value_counts().sort_index().to_dict(),
            'track_utilization': {
                'mainline_in': df['main_line_IN'].value_counts().sort_index().to_dict(),
                'loop_line': df['loop_line'].value_counts().sort_index().to_dict(),
                'mainline_out': df['main_line_OUT'].value_counts().sort_index().to_dict()
            },
            'time_statistics': {
                'avg_dwell_time': df['dwell_time_min'].mean(),
                'avg_speed': df['speed_kmph'].mean(),
                'avg_length': df['length_km'].mean()
            }
        }
        
        return stats

def main():
    """Main function for testing data generation"""
    generator = TrainDataGenerator()
    
    # Generate dataset
    df = generator.generate_realistic_dataset(5000)  # Smaller for testing
    
    # Get statistics
    stats = generator.get_dataset_statistics(df)
    
    # Print statistics
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    print(f"Total samples: {stats['total_samples']:,}")
    
    print(f"\nTrain type distribution:")
    for train_type, count in stats['train_types'].items():
        percentage = (count / stats['total_samples']) * 100
        print(f"  {train_type}: {count:,} ({percentage:.1f}%)")
    
    print(f"\nAverage characteristics:")
    print(f"  Dwell time: {stats['time_statistics']['avg_dwell_time']:.2f} minutes")
    print(f"  Speed: {stats['time_statistics']['avg_speed']:.1f} km/h")
    print(f"  Length: {stats['time_statistics']['avg_length']:.3f} km")
    
    return df

if __name__ == "__main__":
    dataset = main()