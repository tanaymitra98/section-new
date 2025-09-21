#!/usr/bin/env python3
"""
Track Visualization and Simulation Module

Provides real-time visualization of track layout and train movements
with color-coded status indicators.
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class TrackVisualizer:
    """Handles track layout visualization and status display"""
    
    def __init__(self):
        self.track_config = {
            'main_in': {
                'count': 4,
                'positions': [(100, 300 + i * 50) for i in range(4)],
                'length': 200,
                'type': 'entry'
            },
            'main_out': {
                'count': 12,
                'positions': [(500, 100 + i * 40) for i in range(12)],
                'length': 250,
                'type': 'exit'
            },
            'loop': {
                'count': 14,
                'positions': [(300, 50 + i * 35) for i in range(14)],
                'length': 300,
                'type': 'loop'
            }
        }
        
        self.color_scheme = {
            'available': '#00FF00',     # Green
            'occupied': '#FF0000',      # Red
            'entering': '#FFFF00',      # Yellow
            'exiting': '#FFA500',       # Orange
            'maintenance': '#808080',   # Gray
            'track_default': '#E0E0E0', # Light gray
            'track_border': '#404040'   # Dark gray
        }
        
    def create_track_layout(self, track_status: Dict = None) -> go.Figure:
        """
        Create interactive track layout visualization
        
        Args:
            track_status: Dictionary with track occupancy status
            
        Returns:
            Plotly figure with track layout
        """
        if track_status is None:
            track_status = self._get_default_status()
        
        fig = go.Figure()
        
        # Draw main IN tracks (left side)
        self._draw_track_group(fig, 'main_in', track_status.get('main_in', {}), 
                              x_start=50, y_start=200, direction='horizontal')
        
        # Draw junction/switch area
        self._draw_junction(fig, x=350, y=350)
        
        # Draw main OUT tracks (right side with platforms)
        self._draw_track_group(fig, 'main_out', track_status.get('main_out', {}),
                              x_start=650, y_start=100, direction='horizontal', with_platform=True)
        
        # Draw loop tracks (bottom)
        self._draw_track_group(fig, 'loop', track_status.get('loop', {}),
                              x_start=250, y_start=500, direction='horizontal', is_loop=True)
        
        # Add legend
        self._add_legend(fig)
        
        # Update layout
        fig.update_layout(
            title="Real-time Track Status Visualization",
            showlegend=True,
            hovermode='closest',
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[0, 1000]
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[0, 700],
                scaleanchor="x",
                scaleratio=1
            ),
            plot_bgcolor='#F5F5F5',
            paper_bgcolor='white',
            height=700,
            width=1200,
            margin=dict(l=50, r=50, t=50, b=50)
        )
        
        return fig
    
    def _draw_track_group(self, fig: go.Figure, track_type: str, status: Dict,
                         x_start: int, y_start: int, direction: str = 'horizontal',
                         with_platform: bool = False, is_loop: bool = False):
        """Draw a group of tracks with status colors"""
        config = self.track_config[track_type]
        track_count = config['count']
        
        for i in range(track_count):
            track_id = f"{track_type}_{i}"
            track_status = status.get(i, {'status': 'available', 'train_id': None})
            color = self.color_scheme[track_status['status']]
            
            if direction == 'horizontal':
                if is_loop:
                    # Draw loop tracks with curves
                    x_points, y_points = self._generate_loop_track(
                        x_start + (i % 7) * 120,
                        y_start + (i // 7) * 80,
                        i
                    )
                else:
                    # Draw straight horizontal tracks
                    x_points = [x_start, x_start + 250]
                    y_points = [y_start + i * 35, y_start + i * 35]
            else:
                # Draw vertical tracks
                x_points = [x_start + i * 35, x_start + i * 35]
                y_points = [y_start, y_start + 250]
            
            # Draw track line
            fig.add_trace(go.Scatter(
                x=x_points,
                y=y_points,
                mode='lines',
                name=f"{track_type.replace('_', ' ').title()} {i}",
                line=dict(color=color, width=8),
                hovertemplate=f"<b>{track_type.replace('_', ' ').title()} Track {i}</b><br>" +
                             f"Status: {track_status['status']}<br>" +
                             f"Train: {track_status.get('train_id', 'None')}<extra></extra>",
                showlegend=False
            ))
            
            # Add track number label
            mid_x = np.mean(x_points[:2]) if len(x_points) > 2 else np.mean(x_points)
            mid_y = np.mean(y_points[:2]) if len(y_points) > 2 else np.mean(y_points)
            
            fig.add_annotation(
                x=mid_x,
                y=mid_y,
                text=str(i),
                showarrow=False,
                font=dict(color='white', size=10, family="Arial Black"),
                bgcolor=color,
                borderpad=2
            )
            
            # Draw platform for main_out tracks
            if with_platform and i < 12:
                platform_y = y_points[0] - 15
                fig.add_trace(go.Scatter(
                    x=[x_points[0] + 20, x_points[1] - 20],
                    y=[platform_y, platform_y],
                    mode='lines',
                    line=dict(color='#8B4513', width=4, dash='dash'),
                    showlegend=False,
                    hovertemplate=f"Platform {i+1}<extra></extra>"
                ))
            
            # Draw train if present
            if track_status.get('train_id'):
                self._draw_train(fig, track_status['train_id'], 
                               x_points[0] + 30, y_points[0],
                               track_status.get('train_type', 'passenger'))
    
    def _generate_loop_track(self, x_start: int, y_start: int, track_num: int) -> Tuple[List, List]:
        """Generate curved loop track coordinates"""
        if track_num < 12:  # Passenger/Express loop tracks
            # Create a loop shape
            t = np.linspace(0, 1.5 * np.pi, 50)
            radius = 80
            x_points = x_start + radius * np.cos(t)
            y_points = y_start + radius * np.sin(t) * 0.3
        else:  # Goods loop tracks
            # Create longer loop for goods trains
            x_points = [x_start, x_start + 100, x_start + 200, x_start + 300, x_start + 200, x_start + 100, x_start]
            y_points = [y_start, y_start - 20, y_start - 25, y_start, y_start + 25, y_start + 20, y_start]
        
        return x_points, y_points
    
    def _draw_junction(self, fig: go.Figure, x: int, y: int):
        """Draw track junction/switch area"""
        # Draw main junction lines
        junction_lines = [
            # Input convergence
            ([50, x], [250, y]),
            ([50, x], [300, y]),
            ([50, x], [350, y]),
            ([50, x], [400, y]),
            
            # Output divergence
            ([x, 650], [y, 150]),
            ([x, 650], [y, 250]),
            ([x, 650], [y, 350]),
            
            # Loop connections
            ([x, 350], [y, 500]),
            ([x, 450], [y, 550])
        ]
        
        for line_x, line_y in junction_lines:
            fig.add_trace(go.Scatter(
                x=line_x,
                y=line_y,
                mode='lines',
                line=dict(color='#606060', width=2, dash='dot'),
                showlegend=False,
                hoverinfo='skip'
            ))
        
        # Draw junction center
        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode='markers',
            marker=dict(size=20, color='#404040', symbol='diamond'),
            showlegend=False,
            hovertemplate="Junction/Switch Area<extra></extra>"
        ))
    
    def _draw_train(self, fig: go.Figure, train_id: str, x: int, y: int, train_type: str):
        """Draw train icon on track"""
        train_colors = {
            'express': '#FF6B6B',
            'passenger': '#4ECDC4',
            'goods': '#95E77E',
            'freight': '#FFD93D',
            'local': '#6C63FF'
        }
        
        color = train_colors.get(train_type, '#999999')
        
        # Draw train rectangle
        fig.add_shape(
            type="rect",
            x0=x, y0=y-5,
            x1=x+40, y1=y+5,
            fillcolor=color,
            line=dict(color='black', width=1)
        )
        
        # Add train ID text
        fig.add_annotation(
            x=x+20,
            y=y,
            text=train_id[:6],
            showarrow=False,
            font=dict(color='white', size=8),
            bgcolor=color
        )
    
    def _add_legend(self, fig: go.Figure):
        """Add status legend to the figure"""
        legend_items = [
            ('Available', self.color_scheme['available']),
            ('Occupied', self.color_scheme['occupied']),
            ('Train Entering', self.color_scheme['entering']),
            ('Train Exiting', self.color_scheme['exiting']),
            ('Maintenance', self.color_scheme['maintenance'])
        ]
        
        for i, (label, color) in enumerate(legend_items):
            fig.add_trace(go.Scatter(
                x=[None],
                y=[None],
                mode='markers',
                marker=dict(size=10, color=color),
                showlegend=True,
                name=label
            ))
    
    def _get_default_status(self) -> Dict:
        """Get default track status"""
        return {
            'main_in': {i: {'status': 'available', 'train_id': None} for i in range(4)},
            'main_out': {i: {'status': 'available', 'train_id': None} for i in range(12)},
            'loop': {i: {'status': 'available', 'train_id': None} for i in range(14)}
        }


class TrainSimulator:
    """Simulates train movements through the track system"""
    
    def __init__(self):
        self.trains = {}
        self.track_status = {
            'main_in': {},
            'main_out': {},
            'loop': {}
        }
        self.time_step = 0
        self.simulation_speed = 1.0  # Speed multiplier
        
    def add_train(self, train_id: str, train_type: str, entry_track: str, 
                  entry_track_num: int, allocation: Dict):
        """Add a new train to the simulation"""
        self.trains[train_id] = {
            'id': train_id,
            'type': train_type,
            'current_track': entry_track,
            'current_track_num': entry_track_num,
            'allocation': allocation,
            'status': 'entering',
            'progress': 0,
            'entry_time': self.time_step
        }
        
        # Update track status
        self.track_status[entry_track][entry_track_num] = {
            'status': 'entering',
            'train_id': train_id,
            'train_type': train_type
        }
    
    def update_simulation(self) -> Dict:
        """Update simulation state for one time step"""
        self.time_step += 1
        
        for train_id, train in list(self.trains.items()):
            train['progress'] += 10 * self.simulation_speed
            
            if train['progress'] >= 100:
                # Move to next track or complete journey
                self._move_train_to_next_track(train_id)
            elif train['progress'] >= 50:
                # Train fully on track
                track = train['current_track']
                track_num = train['current_track_num']
                if self.track_status[track][track_num]['status'] == 'entering':
                    self.track_status[track][track_num]['status'] = 'occupied'
        
        return self.get_current_state()
    
    def _move_train_to_next_track(self, train_id: str):
        """Move train to the next allocated track"""
        train = self.trains[train_id]
        current = train['current_track']
        
        # Clear current track
        if train['current_track_num'] is not None:
            del self.track_status[current][train['current_track_num']]
        
        # Determine next track
        if current == 'main_in' and train['allocation'].get('main_out') is not None:
            # Move to main_out
            next_track = 'main_out'
            next_num = train['allocation']['main_out']
        elif current == 'main_in' and train['allocation'].get('loop') is not None:
            # Move to loop
            next_track = 'loop'
            next_num = train['allocation']['loop']
        elif current == 'main_out':
            # Exit system
            del self.trains[train_id]
            return
        elif current == 'loop' and train['allocation'].get('main_out') is not None:
            # Move from loop to main_out
            next_track = 'main_out'
            next_num = train['allocation']['main_out']
        else:
            # Exit system
            del self.trains[train_id]
            return
        
        # Update train position
        train['current_track'] = next_track
        train['current_track_num'] = next_num
        train['progress'] = 0
        train['status'] = 'entering'
        
        # Update track status
        self.track_status[next_track][next_num] = {
            'status': 'entering',
            'train_id': train_id,
            'train_type': train['type']
        }
    
    def get_current_state(self) -> Dict:
        """Get current simulation state"""
        # Fill in available status for empty tracks
        state = {
            'main_in': {i: self.track_status['main_in'].get(i, {'status': 'available', 'train_id': None}) 
                       for i in range(4)},
            'main_out': {i: self.track_status['main_out'].get(i, {'status': 'available', 'train_id': None}) 
                        for i in range(12)},
            'loop': {i: self.track_status['loop'].get(i, {'status': 'available', 'train_id': None}) 
                    for i in range(14)}
        }
        
        return {
            'track_status': state,
            'trains': self.trains,
            'time_step': self.time_step
        }
    
    def reset(self):
        """Reset simulation state"""
        self.trains = {}
        self.track_status = {
            'main_in': {},
            'main_out': {},
            'loop': {}
        }
        self.time_step = 0


def create_simulation_animation(train_schedule: List[Dict], speed: float = 1.0) -> Dict:
    """
    Create animation data for train movement simulation
    
    Args:
        train_schedule: List of train entries with timing and allocation
        speed: Animation speed multiplier
        
    Returns:
        Animation data dictionary
    """
    simulator = TrainSimulator()
    simulator.simulation_speed = speed
    visualizer = TrackVisualizer()
    
    frames = []
    max_steps = 200  # Maximum simulation steps
    
    # Sort schedule by arrival time
    sorted_schedule = sorted(train_schedule, key=lambda x: x.get('arrival_time', 0))
    schedule_index = 0
    
    for step in range(max_steps):
        # Add new trains at their scheduled time
        while schedule_index < len(sorted_schedule):
            train = sorted_schedule[schedule_index]
            if train.get('arrival_time', 0) <= step:
                # Add train to simulation
                allocation = train.get('allocation', {})
                entry_track = allocation.get('main_in', 0)
                
                simulator.add_train(
                    train['train_id'],
                    train['train_type'],
                    'main_in',
                    entry_track,
                    allocation
                )
                schedule_index += 1
            else:
                break
        
        # Update simulation
        state = simulator.update_simulation()
        
        # Create frame
        frame_data = {
            'step': step,
            'track_status': state['track_status'],
            'trains': state['trains']
        }
        frames.append(frame_data)
        
        # Stop if no more trains
        if not state['trains'] and schedule_index >= len(sorted_schedule):
            break
    
    return {
        'frames': frames,
        'total_steps': len(frames),
        'speed': speed
    }


if __name__ == "__main__":
    # Test visualization
    visualizer = TrackVisualizer()
    
    # Create sample status
    sample_status = {
        'main_in': {
            0: {'status': 'occupied', 'train_id': 'EXP001', 'train_type': 'express'},
            1: {'status': 'entering', 'train_id': 'PAS002', 'train_type': 'passenger'},
            2: {'status': 'available', 'train_id': None},
            3: {'status': 'available', 'train_id': None}
        },
        'main_out': {
            i: {'status': 'available', 'train_id': None} for i in range(12)
        },
        'loop': {
            i: {'status': 'available', 'train_id': None} for i in range(14)
        }
    }
    sample_status['main_out'][3] = {'status': 'occupied', 'train_id': 'LOC003', 'train_type': 'local'}
    sample_status['loop'][12] = {'status': 'occupied', 'train_id': 'GDS004', 'train_type': 'goods'}
    
    # Create and show figure
    fig = visualizer.create_track_layout(sample_status)
    fig.show()
    
    print("Track visualization created successfully!")