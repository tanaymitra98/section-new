import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrackAllocationConstraints:
    """
    Implements business rules and constraints for track allocation system
    """
    
    def __init__(self):
        # Track configuration
        self.MAIN_LINE_IN_TRACKS = 4
        self.MAIN_LINE_OUT_TRACKS = 12  # For passenger/express with platforms
        self.LOOP_LINES_TOTAL = 14
        self.LOOP_LINES_PASSENGER = 12  # Tracks 0-11 for passenger/express trains
        self.LOOP_LINES_GOODS = 2       # Tracks 12-13 for goods trains
        
        # Track type mappings
        self.main_in_tracks = list(range(self.MAIN_LINE_IN_TRACKS))
        self.main_out_tracks = list(range(self.MAIN_LINE_OUT_TRACKS))
        self.loop_passenger_tracks = list(range(self.LOOP_LINES_PASSENGER))
        self.loop_goods_tracks = list(range(self.LOOP_LINES_PASSENGER, self.LOOP_LINES_TOTAL))
        
        # Train type eligibility rules
        self.train_type_rules = {
            'express': {
                'main_in': True,
                'main_out': True,
                'loop_passenger': True,
                'loop_goods': False
            },
            'passenger': {
                'main_in': True,
                'main_out': True,
                'loop_passenger': True,
                'loop_goods': False
            },
            'local': {
                'main_in': True,
                'main_out': False,  # Local trains don't use main out platforms
                'loop_passenger': True,
                'loop_goods': False
            },
            'goods': {
                'main_in': True,
                'main_out': False,  # Goods trains don't use platforms
                'loop_passenger': False,
                'loop_goods': True
            },
            'freight': {
                'main_in': True,
                'main_out': False,
                'loop_passenger': False,
                'loop_goods': True
            }
        }
        
        # Priority weights (higher value = higher priority)
        self.priority_weights = {
            1: 1.0,   # Highest priority
            2: 0.8,
            3: 0.6,
            4: 0.4,
            5: 0.2    # Lowest priority
        }
        
        # Track capacity and utilization tracking
        self.track_occupancy = {
            'main_in': [0.0] * self.MAIN_LINE_IN_TRACKS,
            'main_out': [0.0] * self.MAIN_LINE_OUT_TRACKS,
            'loop': [0.0] * self.LOOP_LINES_TOTAL
        }
        
    def get_eligible_tracks(self, train_type: str, track_category: str = 'all') -> Dict[str, List[int]]:
        """
        Get eligible tracks for a given train type
        
        Args:
            train_type: Type of train ('express', 'passenger', 'goods', etc.)
            track_category: Specific track category or 'all' for all categories
            
        Returns:
            Dictionary of eligible track lists by category
        """
        if train_type not in self.train_type_rules:
            logger.warning(f"Unknown train type: {train_type}, using default rules")
            train_type = 'passenger'  # Default fallback
        
        rules = self.train_type_rules[train_type]
        eligible_tracks = {}
        
        if track_category in ['all', 'main_in'] and rules['main_in']:
            eligible_tracks['main_in'] = self.main_in_tracks.copy()
        
        if track_category in ['all', 'main_out'] and rules['main_out']:
            eligible_tracks['main_out'] = self.main_out_tracks.copy()
            
        if track_category in ['all', 'loop_passenger'] and rules['loop_passenger']:
            eligible_tracks['loop_passenger'] = self.loop_passenger_tracks.copy()
            
        if track_category in ['all', 'loop_goods'] and rules['loop_goods']:
            eligible_tracks['loop_goods'] = self.loop_goods_tracks.copy()
        
        return eligible_tracks
    
    def calculate_track_utilization_score(self, track_category: str, track_id: int) -> float:
        """
        Calculate current utilization score for a track (0 = empty, 1 = full)
        """
        if track_category == 'main_in' and track_id < len(self.track_occupancy['main_in']):
            return self.track_occupancy['main_in'][track_id]
        elif track_category == 'main_out' and track_id < len(self.track_occupancy['main_out']):
            return self.track_occupancy['main_out'][track_id]
        elif track_category in ['loop_passenger', 'loop_goods'] and track_id < len(self.track_occupancy['loop']):
            return self.track_occupancy['loop'][track_id]
        else:
            return 1.0  # Invalid track is considered fully occupied
    
    def update_track_occupancy(self, track_category: str, track_id: int, 
                             occupancy_time: float, current_time: float = 0.0):
        """
        Update track occupancy based on train assignment
        
        Args:
            track_category: Category of track
            track_id: ID of the track
            occupancy_time: Time the track will be occupied (minutes)
            current_time: Current simulation time
        """
        occupancy_score = min(1.0, occupancy_time / 60.0)  # Normalize to 0-1 scale
        
        if track_category == 'main_in' and track_id < len(self.track_occupancy['main_in']):
            self.track_occupancy['main_in'][track_id] = min(1.0, 
                self.track_occupancy['main_in'][track_id] + occupancy_score)
        elif track_category == 'main_out' and track_id < len(self.track_occupancy['main_out']):
            self.track_occupancy['main_out'][track_id] = min(1.0,
                self.track_occupancy['main_out'][track_id] + occupancy_score)
        elif track_category in ['loop_passenger', 'loop_goods'] and track_id < len(self.track_occupancy['loop']):
            self.track_occupancy['loop'][track_id] = min(1.0,
                self.track_occupancy['loop'][track_id] + occupancy_score)
    
    def calculate_priority_score(self, priority: int, train_type: str) -> float:
        """
        Calculate priority score based on train priority and type
        """
        base_priority = self.priority_weights.get(priority, 0.5)
        
        # Additional priority boost for express trains
        type_boost = 0.0
        if train_type == 'express':
            type_boost = 0.2
        elif train_type == 'passenger':
            type_boost = 0.1
        
        return min(1.0, base_priority + type_boost)
    
    def calculate_delay_penalty(self, dwell_time: float, headway_buffer: float, 
                              peak_hour: bool = False) -> float:
        """
        Calculate delay penalty based on operational constraints
        """
        total_time = dwell_time + headway_buffer
        
        # Base penalty increases with total occupancy time
        base_penalty = min(1.0, total_time / 30.0)  # Normalize by 30 minutes
        
        # Additional penalty during peak hours
        peak_penalty = 0.3 if peak_hour else 0.0
        
        return min(1.0, base_penalty + peak_penalty)
    
    def calculate_throughput_score(self, speed: float, length: float) -> float:
        """
        Calculate throughput contribution score
        """
        # Higher speed and shorter length contribute to better throughput
        speed_score = min(1.0, speed / 160.0)  # Normalize by max speed
        length_penalty = max(0.0, 1.0 - length / 1000.0)  # Penalty for longer trains
        
        return (speed_score + length_penalty) / 2.0
    
    def validate_track_assignment(self, train_type: str, track_category: str, 
                                track_id: int) -> bool:
        """
        Validate if a track assignment is allowed based on business rules
        """
        eligible_tracks = self.get_eligible_tracks(train_type)
        
        if track_category == 'main_in':
            return track_id in eligible_tracks.get('main_in', [])
        elif track_category == 'main_out':
            return track_id in eligible_tracks.get('main_out', [])
        elif track_category == 'loop_passenger':
            return track_id in eligible_tracks.get('loop_passenger', [])
        elif track_category == 'loop_goods':
            return track_id in eligible_tracks.get('loop_goods', [])
        
        return False
    
    def create_constraint_mask(self, train_types: List[str]) -> Dict[str, np.ndarray]:
        """
        Create constraint masks for model training
        
        Args:
            train_types: List of train types in the batch
            
        Returns:
            Dictionary of constraint masks for each track category
        """
        batch_size = len(train_types)
        
        # Initialize masks (1 = allowed, 0 = not allowed)
        masks = {
            'main_in': np.ones((batch_size, self.MAIN_LINE_IN_TRACKS + 1)),  # +1 for no assignment
            'main_out': np.zeros((batch_size, self.MAIN_LINE_OUT_TRACKS + 1)),
            'loop': np.zeros((batch_size, self.LOOP_LINES_TOTAL + 1))
        }
        
        for i, train_type in enumerate(train_types):
            eligible_tracks = self.get_eligible_tracks(train_type)
            
            # Set main_out eligibility
            if 'main_out' in eligible_tracks:
                for track_id in eligible_tracks['main_out']:
                    masks['main_out'][i, track_id + 1] = 1  # +1 for no assignment at index 0
                masks['main_out'][i, 0] = 1  # Always allow no assignment
            else:
                masks['main_out'][i, 0] = 1  # Only allow no assignment
            
            # Set loop track eligibility
            if 'loop_passenger' in eligible_tracks:
                for track_id in eligible_tracks['loop_passenger']:
                    masks['loop'][i, track_id + 1] = 1
            if 'loop_goods' in eligible_tracks:
                for track_id in eligible_tracks['loop_goods']:
                    masks['loop'][i, track_id + 1] = 1
            masks['loop'][i, 0] = 1  # Always allow no assignment
        
        return masks
    
    def calculate_comprehensive_score(self, train_data: Dict) -> float:
        """
        Calculate comprehensive score for track allocation decision
        
        Args:
            train_data: Dictionary containing train information
            
        Returns:
            Comprehensive score (higher is better)
        """
        # Priority score (40% weight)
        priority_score = self.calculate_priority_score(
            train_data.get('priority', 3), 
            train_data.get('train_type', 'passenger')
        )
        
        # Throughput score (30% weight)
        throughput_score = self.calculate_throughput_score(
            train_data.get('speed_kmph', 80),
            train_data.get('length_km', 500)
        )
        
        # Delay penalty (20% weight) - inverted so lower delay is better
        delay_penalty = self.calculate_delay_penalty(
            train_data.get('dwell_time_min', 10),
            train_data.get('headway_buffer_min', 5),
            train_data.get('is_peak_hour', False)
        )
        delay_score = 1.0 - delay_penalty
        
        # Track utilization score (10% weight)
        track_category = train_data.get('assigned_track_category', 'main_in')
        track_id = train_data.get('assigned_track_id', 0)
        utilization_score = 1.0 - self.calculate_track_utilization_score(track_category, track_id)
        
        # Weighted combination
        comprehensive_score = (
            0.4 * priority_score +
            0.3 * throughput_score +
            0.2 * delay_score +
            0.1 * utilization_score
        )
        
        return comprehensive_score
    
    def reset_occupancy(self):
        """Reset all track occupancy to zero"""
        self.track_occupancy = {
            'main_in': [0.0] * self.MAIN_LINE_IN_TRACKS,
            'main_out': [0.0] * self.MAIN_LINE_OUT_TRACKS,
            'loop': [0.0] * self.LOOP_LINES_TOTAL
        }
    
    def get_track_statistics(self) -> Dict:
        """Get current track utilization statistics"""
        return {
            'main_in_utilization': {
                'average': np.mean(self.track_occupancy['main_in']),
                'max': np.max(self.track_occupancy['main_in']),
                'min': np.min(self.track_occupancy['main_in'])
            },
            'main_out_utilization': {
                'average': np.mean(self.track_occupancy['main_out']),
                'max': np.max(self.track_occupancy['main_out']),
                'min': np.min(self.track_occupancy['main_out'])
            },
            'loop_utilization': {
                'average': np.mean(self.track_occupancy['loop']),
                'max': np.max(self.track_occupancy['loop']),
                'min': np.min(self.track_occupancy['loop'])
            }
        }

class SchedulingOptimizer:
    """
    Optimization engine for train scheduling and track allocation
    """
    
    def __init__(self, constraints: TrackAllocationConstraints):
        self.constraints = constraints
    
    def greedy_track_assignment(self, trains_df: pd.DataFrame) -> pd.DataFrame:
        """
        Greedy algorithm for track assignment as baseline/fallback
        """
        results = trains_df.copy()
        results['assigned_main_in'] = -1
        results['assigned_main_out'] = -1  
        results['assigned_loop'] = -1
        results['assignment_score'] = 0.0
        
        # Sort by priority and arrival time
        sorted_trains = results.sort_values(['priority', 'arrival_time']).reset_index(drop=True)
        
        for idx, train in sorted_trains.iterrows():
            train_data = train.to_dict()
            eligible_tracks = self.constraints.get_eligible_tracks(train['train_type'])
            
            best_score = -1
            best_assignment = {}
            
            # Try main_in tracks
            if 'main_in' in eligible_tracks:
                for track_id in eligible_tracks['main_in']:
                    utilization = self.constraints.calculate_track_utilization_score('main_in', track_id)
                    if utilization < 0.8:  # Track not too busy
                        train_data['assigned_track_category'] = 'main_in'
                        train_data['assigned_track_id'] = track_id
                        score = self.constraints.calculate_comprehensive_score(train_data)
                        if score > best_score:
                            best_score = score
                            best_assignment = {'main_in': track_id}
            
            # Try main_out tracks for eligible trains
            if 'main_out' in eligible_tracks:
                for track_id in eligible_tracks['main_out']:
                    utilization = self.constraints.calculate_track_utilization_score('main_out', track_id)
                    if utilization < 0.8:
                        train_data['assigned_track_category'] = 'main_out'
                        train_data['assigned_track_id'] = track_id
                        score = self.constraints.calculate_comprehensive_score(train_data)
                        if score > best_score:
                            best_score = score
                            best_assignment = {'main_out': track_id}
            
            # Try loop tracks
            for loop_category in ['loop_passenger', 'loop_goods']:
                if loop_category in eligible_tracks:
                    for track_id in eligible_tracks[loop_category]:
                        utilization = self.constraints.calculate_track_utilization_score('loop', track_id)
                        if utilization < 0.8:
                            train_data['assigned_track_category'] = 'loop'
                            train_data['assigned_track_id'] = track_id
                            score = self.constraints.calculate_comprehensive_score(train_data)
                            if score > best_score:
                                best_score = score
                                best_assignment = {'loop': track_id}
            
            # Apply best assignment
            if best_assignment:
                for track_type, track_id in best_assignment.items():
                    results.loc[idx, f'assigned_{track_type}'] = track_id
                    if track_type == 'main_in':
                        self.constraints.update_track_occupancy('main_in', track_id, 
                                                              train['dwell_time_min'] + train['headway_buffer_min'])
                    elif track_type == 'main_out':
                        self.constraints.update_track_occupancy('main_out', track_id,
                                                              train['dwell_time_min'] + train['headway_buffer_min'])
                    elif track_type == 'loop':
                        self.constraints.update_track_occupancy('loop', track_id,
                                                              train['dwell_time_min'] + train['headway_buffer_min'])
                
                results.loc[idx, 'assignment_score'] = best_score
        
        return results

# Example usage
if __name__ == "__main__":
    # Test the constraint system
    constraints = TrackAllocationConstraints()
    
    # Test train type eligibility
    express_tracks = constraints.get_eligible_tracks('express')
    print("Express train eligible tracks:", express_tracks)
    
    goods_tracks = constraints.get_eligible_tracks('goods')
    print("Goods train eligible tracks:", goods_tracks)
    
    # Test constraint masks
    train_types = ['express', 'passenger', 'goods', 'freight']
    masks = constraints.create_constraint_mask(train_types)
    print("Constraint masks shape:")
    for category, mask in masks.items():
        print(f"  {category}: {mask.shape}")
    
    # Test track statistics
    stats = constraints.get_track_statistics()
    print("Track utilization statistics:", stats)