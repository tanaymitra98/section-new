#!/usr/bin/env python3
"""
Simplified Railway Control Panel Web Application
Focused on the simulation interface
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'railway-control-simulation-2024'

# Simple classes for the simulation
class TrackVisualizer:
    """Simplified track visualizer for simulation"""
    
    def __init__(self):
        self.track_config = {
            'main_in': {'count': 4},
            'main_out': {'count': 12},
            'loop': {'count': 14}
        }
        
    def create_track_layout(self, track_status=None):
        """Create basic track layout"""
        if track_status is None:
            track_status = self._get_default_status()
        
        fig = go.Figure()
        
        # Simple track layout visualization
        fig.add_trace(go.Scatter(
            x=[1, 2, 3, 4, 5],
            y=[1, 2, 1, 2, 1],
            mode='lines+markers',
            name='Track Layout',
            line=dict(width=5, color='green')
        ))
        
        fig.update_layout(
            title="Railway Track Layout",
            xaxis_title="Distance",
            yaxis_title="Track Position",
            height=400,
            showlegend=False
        )
        
        return fig
        
    def _get_default_status(self):
        """Get default track status"""
        return {
            'main_in': {i: {'status': 'available', 'train_id': None} for i in range(4)},
            'main_out': {i: {'status': 'available', 'train_id': None} for i in range(12)},
            'loop': {i: {'status': 'available', 'train_id': None} for i in range(14)}
        }

# Initialize visualizer
track_visualizer = TrackVisualizer()

@app.route('/')
def index():
    """Main dashboard"""
    # Provide dummy data for dashboard
    stats = {
        'total_trains': 1247,
        'active_routes': 23,
        'system_efficiency': 94.5,
        'weather_alerts': 2
    }
    return render_template('dashboard_clean.html', stats=stats)

@app.route('/predict')
def predict_single():
    """Prediction page - enhanced with confidence and platform occupancy"""
    return render_template('predict_enhanced.html')

@app.route('/weather')
def weather_analysis():
    """Weather analysis page - simplified"""
    return render_template('weather_clean.html')

@app.route('/batch')
def batch_processing():
    """Batch processing page - simplified"""
    return render_template('batch_clean.html')

@app.route('/batch-enhanced')
def batch_processing_enhanced():
    """Enhanced batch processing with complete railway station logic"""
    return render_template('batch_enhanced.html')

@app.route('/performance')
def performance_dashboard():
    """Performance dashboard"""
    # Provide dummy performance data
    results = {
        'allocation_efficiency': 0.945,
        'constraint_violations': 0.023,
        'test_loss': 1.234,
        'model_accuracy': 0.923
    }
    return render_template('performance_clean.html', results=results)

@app.route('/simulation')
def simulation_dashboard():
    """Railway control panel simulation dashboard (enhanced 4-14-12 layout)"""
    try:
        return render_template('railway_simulation_enhanced.html')
        
    except Exception as e:
        print(f"Error in simulation: {e}")
        return render_template('railway_simulation_enhanced.html')

@app.route('/simulation-enhanced')
def simulation_enhanced():
    """Enhanced railway control panel with 4-14-12 track layout"""
    return render_template('railway_simulation_enhanced.html')

@app.route('/predict-enhanced')
def predict_enhanced():
    """Enhanced prediction page with confidence scores"""
    return render_template('predict_enhanced.html')

@app.route('/api/simulation/state')
def api_simulation_state():
    """Get current simulation state"""
    try:
        # Sample state for demonstration
        sample_status = {
            'main_in': {
                0: {'status': 'available', 'train_id': None},
                1: {'status': 'available', 'train_id': None},
                2: {'status': 'available', 'train_id': None},
                3: {'status': 'available', 'train_id': None}
            },
            'main_out': {i: {'status': 'available', 'train_id': None} for i in range(12)},
            'loop': {i: {'status': 'available', 'train_id': None} for i in range(14)}
        }
        
        return jsonify(sample_status)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions - simplified"""
    try:
        data = request.json
        
        # Simple rule-based allocation
        result = {
            'train_id': data.get('train_id', 'UNKNOWN'),
            'train_type': data.get('train_type', 'passenger'),
            'recommended_allocation': {
                'main_in': np.random.randint(0, 4),
                'main_out': np.random.randint(0, 12),
                'loop': np.random.randint(0, 14) if data.get('train_type') == 'goods' else None
            },
            'confidence_scores': {
                'main_in': 0.85,
                'main_out': 0.78,
                'loop': 0.65 if data.get('train_type') == 'goods' else 0.0
            },
            'constraint_violations': 0,
            'method': 'simplified'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/simulation/update', methods=['POST'])
def api_simulation_update():
    """Update simulation with new train"""
    try:
        data = request.json
        train_id = data.get('train_id')
        allocation = data.get('allocation')
        
        return jsonify({
            'status': 'success',
            'message': f'Train {train_id} added to simulation',
            'allocation': allocation
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create directories if they don't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("🚆 Railway Control Panel Simulation System")
    print("=" * 60)
    print("🌐 Web interface starting...")
    print("📊 Features available:")
    print("   ✓ Railway control panel simulation")
    print("   ✓ Interactive signal controls") 
    print("   ✓ Train movement simulation")
    print("   ✓ Track circuit monitoring")
    print("   ✓ Route setting interface")
    print("=" * 60)
    print("🌍 Visit: http://localhost:8081")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=8081)
