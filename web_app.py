#!/usr/bin/env python3
"""
Weather-Aware Train Track Allocation System - Web Application

A comprehensive web interface for the weather-aware train track allocation system
with real-time predictions, weather monitoring, and interactive visualizations.
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from flask_wtf import FlaskForm
from wtforms import StringField, SelectField, FloatField, DateTimeField, IntegerField, SubmitField
from wtforms.validators import DataRequired, NumberRange
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Import our modules
try:
    from weather_integration import WeatherImpactAnalyzer, OpenWeatherMapProvider, generate_sample_weather_data
    from track_constraints import TrackAllocationConstraints
    from predict_and_evaluate import TrackAllocationPredictor, PerformanceAnalyzer
    from train_model_weather import create_sample_data_with_weather
    from track_visualization import TrackVisualizer, TrainSimulator, create_simulation_animation
    from weather_api_config import WeatherAPIClient
except ImportError as e:
    print(f"Warning: Some modules not available: {e}")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'weather-train-allocation-secret-key-2024'

# Global variables for model and components
predictor = None
weather_analyzer = None
constraints = None

class TrainPredictionForm(FlaskForm):
    """Form for single train prediction"""
    train_id = StringField('Train ID', validators=[DataRequired()], default='EXP001')
    train_type = SelectField('Train Type', choices=[
        ('express', 'Express'),
        ('passenger', 'Passenger'),
        ('goods', 'Goods'),
        ('freight', 'Freight'),
        ('local', 'Local')
    ], validators=[DataRequired()])
    priority = IntegerField('Priority (1-5)', validators=[DataRequired(), NumberRange(min=1, max=5)], default=2)
    arrival_time = DateTimeField('Arrival Time', validators=[DataRequired()], 
                                format='%Y-%m-%d %H:%M', default=datetime.now)
    dwell_time_min = FloatField('Dwell Time (minutes)', validators=[DataRequired(), NumberRange(min=1, max=60)], default=10)
    length_km = FloatField('Train Length (km)', validators=[DataRequired(), NumberRange(min=50, max=1000)], default=400)
    speed_kmph = FloatField('Operating Speed (km/h)', validators=[DataRequired(), NumberRange(min=40, max=200)], default=100)
    headway_buffer_min = FloatField('Headway Buffer (minutes)', validators=[DataRequired(), NumberRange(min=1, max=30)], default=5)
    submit = SubmitField('Predict Track Allocation')

class WeatherForm(FlaskForm):
    """Form for weather analysis"""
    temperature = FloatField('Temperature (°C)', validators=[DataRequired(), NumberRange(min=-40, max=60)], default=25)
    humidity = FloatField('Humidity (%)', validators=[DataRequired(), NumberRange(min=0, max=100)], default=60)
    precipitation = FloatField('Precipitation (mm/h)', validators=[DataRequired(), NumberRange(min=0, max=200)], default=0)
    wind_speed = FloatField('Wind Speed (km/h)', validators=[DataRequired(), NumberRange(min=0, max=150)], default=10)
    visibility = FloatField('Visibility (km)', validators=[DataRequired(), NumberRange(min=0, max=20)], default=10)
    pressure = FloatField('Pressure (hPa)', validators=[DataRequired(), NumberRange(min=900, max=1100)], default=1013)
    submit = SubmitField('Analyze Weather Impact')

def initialize_components():
    """Initialize model and analysis components"""
    global predictor, weather_analyzer, constraints
    
    try:
        # Initialize components
        try:
            from weather_integration import WeatherImpactAnalyzer
            weather_analyzer = WeatherImpactAnalyzer()
        except ImportError:
            weather_analyzer = None
            print("Weather analyzer not available")
            
        try:
            from track_constraints import TrackAllocationConstraints
            constraints = TrackAllocationConstraints()
        except ImportError:
            constraints = None
            print("Track constraints not available")
        
        # Look for trained model
        model_files = []
        if os.path.exists('./models'):
            model_files = [f for f in os.listdir('./models') if f.endswith('.h5')]
        
        if model_files:
            latest_model = sorted(model_files)[-1]
            model_path = f'./models/{latest_model}'
            print(f"Loading model: {model_path}")
            try:
                from predict_and_evaluate import TrackAllocationPredictor
                predictor = TrackAllocationPredictor(model_path)
            except ImportError:
                predictor = None
                print("Predictor not available")
        else:
            print("No trained model found. Prediction features will be limited.")
            predictor = None
            
    except Exception as e:
        print(f"Error initializing components: {e}")
        weather_analyzer = None
        constraints = None
        predictor = None

@app.route('/')
def index():
    """Main dashboard"""
    # Prepare stats for the dashboard
    stats = {
        'total_trains': 42,
        'active_trains': 12,
        'delayed_trains': 3,
        'on_time_percentage': 85,
        'weather_status': 'Clear',
        'system_health': 'Operational'
    }
    
    # Sample recent activities
    recent_activities = [
        {'time': '2 min ago', 'message': 'Train EXP001 arrived at Platform 3', 'type': 'success'},
        {'time': '5 min ago', 'message': 'Train PAS002 delayed by 10 minutes', 'type': 'warning'},
        {'time': '12 min ago', 'message': 'Track allocation optimized for rush hour', 'type': 'info'}
    ]
    
    return render_template('dashboard_clean.html', stats=stats, recent_activities=recent_activities)

@app.route('/predict', methods=['GET', 'POST'])
def predict_single():
    """Single train prediction page - using enhanced template"""
    # Use the enhanced prediction template
    return render_template('predict_enhanced.html')

@app.route('/weather', methods=['GET', 'POST'])
def weather_analysis():
    """Weather impact analysis page - using clean template"""
    # Use the clean weather template
    return render_template('weather_clean.html')

@app.route('/weather_old', methods=['GET', 'POST'])
def weather_analysis_old():
    """Weather impact analysis page (old form-based)"""
    form = WeatherForm()
    
    if form.validate_on_submit():
        try:
            # Create weather conditions object
            from weather_integration import WeatherConditions
            
            weather = WeatherConditions(
                timestamp=datetime.now(),
                temperature_celsius=form.temperature.data,
                humidity_percent=form.humidity.data,
                precipitation_mm=form.precipitation.data,
                wind_speed_kmh=form.wind_speed.data,
                wind_direction_degrees=180.0,  # Default
                visibility_km=form.visibility.data,
                weather_code=get_weather_code(form.precipitation.data, form.visibility.data),
                pressure_hpa=form.pressure.data,
                uv_index=5.0  # Default
            )
            
            # Analyze weather impact
            impact_scores = weather_analyzer.calculate_weather_impact_score(weather)
            recommendations = weather_analyzer.get_operational_recommendations(weather)
            
            # Create weather visualization
            weather_chart = create_weather_impact_chart(impact_scores, weather)
            
            return render_template('weather_result.html',
                                 weather=weather,
                                 impact_scores=impact_scores,
                                 recommendations=recommendations,
                                 chart=weather_chart)
                                 
        except Exception as e:
            flash(f'Error in weather analysis: {str(e)}', 'error')
    
    return render_template('weather_form.html', form=form)

@app.route('/batch')
def batch_processing():
    """Batch processing page - using enhanced template"""
    # Generate sample trains data
    import random
    trains = []
    train_types = ['Express', 'Passenger', 'Local', 'Goods', 'Freight']
    platforms = list(range(1, 15))
    
    for i in range(20):
        trains.append({
            'id': f'TRAIN{i+1:03d}',
            'type': random.choice(train_types),
            'arrival': f'{random.randint(8,20):02d}:{random.randint(0,59):02d}',
            'platform': random.choice(platforms),
            'priority': random.randint(1, 5),
            'status': random.choice(['On Time', 'Delayed', 'Approaching', 'Departed']),
            'delay': random.randint(0, 30) if random.random() > 0.7 else 0
        })
    
    return render_template('batch_enhanced.html', trains=trains)

@app.route('/batch_old')
def batch_processing_old():
    """Batch processing page with sample data (old version)"""
    try:
        # Generate sample batch data
        sample_data, weather_data = create_sample_data_with_weather(50)
        
        # Ensure required columns exist
        required_cols = ['train_id', 'train_type', 'priority', 'arrival_time', 'speed_kmph', 'length_km', 'dwell_time_min']
        for col in required_cols:
            if col not in sample_data.columns:
                if col == 'train_id':
                    sample_data[col] = [f'TRAIN{i:03d}' for i in range(len(sample_data))]
                elif col == 'train_type':
                    sample_data[col] = np.random.choice(['express', 'passenger', 'local', 'goods'], len(sample_data))
                elif col == 'priority':
                    sample_data[col] = np.random.randint(1, 6, len(sample_data))
                elif col == 'arrival_time':
                    sample_data[col] = pd.date_range(start='now', periods=len(sample_data), freq='10min')
                elif col == 'speed_kmph':
                    sample_data[col] = np.random.uniform(60, 150, len(sample_data))
                elif col == 'length_km':
                    sample_data[col] = np.random.uniform(200, 800, len(sample_data))
                elif col == 'dwell_time_min':
                    sample_data[col] = np.random.uniform(5, 20, len(sample_data))
        
        # Create summary statistics
        stats = {
            'total_trains': len(sample_data),
            'train_types': sample_data['train_type'].value_counts().to_dict() if 'train_type' in sample_data.columns else {},
            'avg_priority': float(sample_data['priority'].mean()) if 'priority' in sample_data.columns else 3.0,
            'time_range': f"{sample_data['arrival_time'].min()} to {sample_data['arrival_time'].max()}" if 'arrival_time' in sample_data.columns else "N/A"
        }
        
        # Create batch visualization
        batch_chart = create_batch_overview_chart(sample_data)
        
        return render_template('batch_processing.html',
                             data=sample_data.head(20).to_dict('records'),
                             stats=stats,
                             chart=batch_chart)
                             
    except Exception as e:
        print(f"Batch processing error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Return with empty data but still render the page
        empty_stats = {
            'total_trains': 0,
            'train_types': {},
            'avg_priority': 0,
            'time_range': "N/A"
        }
        flash(f'Error in batch processing: {str(e)}', 'error')
        return render_template('batch_processing.html', data=[], stats=empty_stats, chart=None)

@app.route('/performance')
def performance_dashboard():
    """Performance metrics dashboard - using clean template"""
    # Prepare sample performance data
    results = {
        'allocation_efficiency': 0.92,
        'average_delay': 5.2,
        'throughput': 85,
        'accuracy': 0.88,
        'model_version': 'v2.1.0',
        'last_update': datetime.now().strftime('%Y-%m-%d %H:%M')
    }
    
    # Sample metrics history
    metrics_history = [
        {'date': '2024-01-01', 'efficiency': 0.85, 'accuracy': 0.82},
        {'date': '2024-01-02', 'efficiency': 0.87, 'accuracy': 0.84},
        {'date': '2024-01-03', 'efficiency': 0.90, 'accuracy': 0.86},
        {'date': '2024-01-04', 'efficiency': 0.92, 'accuracy': 0.88}
    ]
    
    return render_template('performance_clean.html', results=results, metrics_history=metrics_history)

@app.route('/performance_old')
def performance_dashboard_old():
    """Performance metrics dashboard (old version)"""
    try:
        # Load latest results
        results_files = []
        if os.path.exists('./results'):
            results_files = [f for f in os.listdir('./results') if f.startswith('results_') and f.endswith('.json')]
        
        if results_files:
            latest_results = sorted(results_files)[-1]
            with open(f'./results/{latest_results}', 'r') as f:
                results = json.load(f)
            
            # Create performance charts
            performance_chart = create_performance_dashboard_chart(results)
            
            return render_template('performance.html',
                                 results=results,
                                 chart=performance_chart,
                                 model_file=latest_results)
        else:
            # Create dummy performance data
            dummy_results = create_dummy_performance_data()
            performance_chart = create_performance_dashboard_chart(dummy_results)
            
            return render_template('performance.html',
                                 results=dummy_results,
                                 chart=performance_chart,
                                 model_file="No model results found")
                                 
    except Exception as e:
        flash(f'Error loading performance data: {str(e)}', 'error')
        return render_template('performance.html', results={}, chart=None, model_file="Error")

@app.route('/api/weather/<float:lat>/<float:lon>')
def api_weather(lat, lon):
    """API endpoint for weather data"""
    try:
        # Use WeatherAPI.com for real weather data
        weather_client = WeatherAPIClient()
        location = f"{lat},{lon}"
        weather_data = weather_client.get_current_weather(location)
        
        if weather_data:
            return jsonify(weather_data)
        else:
            # Fallback to sample data if API fails
            weather_data = {
                'temperature': np.random.normal(25, 10),
                'humidity': np.random.normal(60, 20).clip(0, 100),
                'precipitation': np.random.exponential(0.5).clip(0, 50),
                'wind_speed': np.random.gamma(2, 5).clip(0, 100),
                'visibility': 10 - np.random.exponential(1).clip(0, 9),
                'pressure': np.random.normal(1013, 10),
                'timestamp': datetime.now().isoformat()
            }
            return jsonify(weather_data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/weather/live/<string:location>')
def api_weather_live(location="Mumbai"):
    """Get live weather for a specific location"""
    try:
        weather_client = WeatherAPIClient()
        impact_data = weather_client.get_weather_impact_for_trains(location)
        current_weather = weather_client.get_current_weather(location)
        
        return jsonify({
            'location': location,
            'current': current_weather,
            'impact': impact_data,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        if predictor:
            result = predictor.predict_single_train(data)
            return jsonify(result)
        else:
            result = rule_based_prediction(data)
            return jsonify(result)
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/simulation')
def simulation_dashboard():
    """Track simulation dashboard - using enhanced template"""
    # Use the enhanced simulation template
    return render_template('railway_simulation_enhanced.html')

@app.route('/api/simulation/state')
def api_simulation_state():
    """Get current simulation state"""
    try:
        # This would get the current state from the simulator
        # For now, return sample state
        visualizer = TrackVisualizer()
        sample_status = {
            'main_in': {
                0: {'status': 'occupied', 'train_id': 'EXP001', 'train_type': 'express'},
                1: {'status': 'entering', 'train_id': 'PAS002', 'train_type': 'passenger'},
                2: {'status': 'available', 'train_id': None},
                3: {'status': 'available', 'train_id': None}
            },
            'main_out': {i: {'status': 'available', 'train_id': None} for i in range(12)},
            'loop': {i: {'status': 'available', 'train_id': None} for i in range(14)}
        }
        sample_status['main_out'][3] = {'status': 'occupied', 'train_id': 'LOC003', 'train_type': 'local'}
        sample_status['loop'][12] = {'status': 'occupied', 'train_id': 'GDS004', 'train_type': 'goods'}
        
        return jsonify(sample_status)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/simulation/update', methods=['POST'])
def api_simulation_update():
    """Update simulation with new train"""
    try:
        data = request.json
        train_id = data.get('train_id')
        allocation = data.get('allocation')
        
        # This would add the train to the actual simulation
        # For now, return success
        return jsonify({
            'status': 'success',
            'message': f'Train {train_id} added to simulation',
            'allocation': allocation
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def rule_based_prediction(train_data):
    """Fallback rule-based prediction when no model is available"""
    train_type = train_data.get('train_type', 'passenger')
    priority = train_data.get('priority', 3)
    
    # Simple rule-based track assignment
    if train_type in ['express', 'passenger']:
        main_out_track = min(priority - 1, 11)  # Higher priority gets lower track number
        loop_track = min(priority - 1, 11) if np.random.random() > 0.5 else None
    else:  # goods, freight
        main_out_track = None
        loop_track = 12 if train_type == 'goods' else 13  # Goods tracks
    
    main_in_track = np.random.randint(0, 4)  # Random main in track
    
    return {
        'train_id': train_data.get('train_id', 'unknown'),
        'train_type': train_type,
        'recommended_allocation': {
            'main_in': main_in_track,
            'main_out': main_out_track,
            'loop': loop_track
        },
        'confidence_scores': {
            'main_in': 0.8,
            'main_out': 0.7 if main_out_track is not None else 0.0,
            'loop': 0.6 if loop_track is not None else 0.0
        },
        'constraint_violations': 0,
        'method': 'rule_based'
    }

def get_weather_code(precipitation, visibility):
    """Determine weather code from conditions"""
    if precipitation > 10:
        return 'Rain'
    elif visibility < 2:
        return 'Fog'
    elif precipitation > 0:
        return 'Clouds'
    else:
        return 'Clear'

def create_prediction_visualization(result):
    """Create visualization for prediction results"""
    allocation = result['recommended_allocation']
    confidence = result['confidence_scores']
    
    # Create subplot
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Track Recommendations', 'Confidence Scores', 'Track Layout', 'Allocation Summary'),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "scatter"}, {"type": "pie"}]]
    )
    
    # Track recommendations
    tracks = list(allocation.keys())
    track_nums = [allocation[t] if allocation[t] is not None else -1 for t in tracks]
    
    fig.add_trace(
        go.Bar(x=tracks, y=track_nums, name='Assigned Tracks', marker_color='lightblue'),
        row=1, col=1
    )
    
    # Confidence scores
    conf_scores = list(confidence.values())
    fig.add_trace(
        go.Bar(x=tracks, y=conf_scores, name='Confidence', marker_color='lightgreen'),
        row=1, col=2
    )
    
    # Track layout visualization
    fig.add_trace(
        go.Scatter(
            x=['Main IN', 'Main OUT', 'Loop'],
            y=[4, 12, 14],
            mode='markers+text',
            marker=dict(size=[30, 60, 70], color='orange'),
            text=['4 tracks', '12 tracks', '14 tracks'],
            name='Track Capacity'
        ),
        row=2, col=1
    )
    
    # Allocation summary pie
    allocated = sum(1 for v in allocation.values() if v is not None)
    unallocated = len(allocation) - allocated
    
    fig.add_trace(
        go.Pie(labels=['Allocated', 'Unallocated'], values=[allocated, unallocated],
               marker_colors=['green', 'red']),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=True, title_text=f"Prediction Results for Train {result['train_id']}")
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_weather_impact_chart(impact_scores, weather):
    """Create weather impact visualization"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Impact Scores', 'Weather Conditions', 'Severity Gauge', 'Operational Impact'),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "indicator"}, {"type": "radar"}]]
    )
    
    # Impact scores
    impacts = list(impact_scores.keys())
    scores = list(impact_scores.values())
    
    fig.add_trace(
        go.Bar(x=impacts, y=scores, name='Impact Scores',
               marker_color=['red' if s > 0.7 else 'orange' if s > 0.3 else 'green' for s in scores]),
        row=1, col=1
    )
    
    # Weather conditions
    conditions = ['Temperature', 'Humidity', 'Precipitation', 'Wind Speed', 'Visibility', 'Pressure']
    values = [weather.temperature_celsius, weather.humidity_percent, weather.precipitation_mm,
             weather.wind_speed_kmh, weather.visibility_km, weather.pressure_hpa]
    
    fig.add_trace(
        go.Bar(x=conditions, y=values, name='Weather Values', marker_color='lightblue'),
        row=1, col=2
    )
    
    # Severity gauge
    overall_severity = impact_scores.get('overall_severity', 0)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=overall_severity,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Overall Severity"},
            gauge={'axis': {'range': [None, 1]},
                  'bar': {'color': "darkblue"},
                  'steps': [{'range': [0, 0.3], 'color': "lightgray"},
                           {'range': [0.3, 0.7], 'color': "yellow"},
                           {'range': [0.7, 1], 'color': "red"}],
                  'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 0.8}}
        ),
        row=2, col=1
    )
    
    # Operational impact radar
    categories = ['Speed', 'Safety', 'Capacity', 'Delay Risk', 'Maintenance']
    impact_values = [impact_scores.get(f'{cat.lower().replace(" ", "_")}_impact', 0) for cat in categories]
    
    fig.add_trace(
        go.Scatterpolar(
            r=impact_values,
            theta=categories,
            fill='toself',
            name='Impact Profile'
        ),
        row=2, col=2
    )
    
    fig.update_layout(height=600, title_text=f"Weather Impact Analysis - {weather.weather_code}")
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_batch_overview_chart(data):
    """Create batch processing overview chart"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Train Types Distribution', 'Priority Distribution', 
                       'Arrival Timeline', 'Speed vs Length'),
        specs=[[{"type": "pie"}, {"type": "histogram"}],
               [{"type": "scatter"}, {"type": "scatter"}]]
    )
    
    # Train types pie chart
    type_counts = data['train_type'].value_counts()
    fig.add_trace(
        go.Pie(labels=type_counts.index, values=type_counts.values, name="Train Types"),
        row=1, col=1
    )
    
    # Priority histogram
    fig.add_trace(
        go.Histogram(x=data['priority'], name="Priority Distribution", marker_color='lightcoral'),
        row=1, col=2
    )
    
    # Arrival timeline
    fig.add_trace(
        go.Scatter(x=data['arrival_time'], y=data['priority'], 
                  mode='markers', name="Arrival Timeline",
                  marker=dict(color=data['priority'], colorscale='Viridis')),
        row=2, col=1
    )
    
    # Speed vs Length scatter
    fig.add_trace(
        go.Scatter(x=data['length_km'], y=data['speed_kmph'], 
                  mode='markers', name="Speed vs Length",
                  marker=dict(color=data['train_type'].astype('category').cat.codes)),
        row=2, col=2
    )
    
    fig.update_layout(height=600, title_text="Batch Processing Overview")
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_performance_dashboard_chart(results):
    """Create performance dashboard chart"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Model Accuracy', 'Constraint Compliance', 
                       'Track Performance', 'Overall Metrics'),
        specs=[[{"type": "bar"}, {"type": "indicator"}],
               [{"type": "bar"}, {"type": "pie"}]]
    )
    
    # Model accuracy by track type
    if 'individual_track_accuracy' in results:
        track_types = list(results['individual_track_accuracy'].keys())
        accuracies = list(results['individual_track_accuracy'].values())
        
        fig.add_trace(
            go.Bar(x=track_types, y=accuracies, name='Track Accuracy',
                   marker_color='lightgreen'),
            row=1, col=1
        )
    
    # Constraint compliance gauge
    violation_rate = results.get('constraint_violations', 0.1)
    compliance_rate = 1 - violation_rate
    
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=compliance_rate,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Compliance Rate"},
            gauge={'axis': {'range': [None, 1]},
                  'bar': {'color': "green"},
                  'steps': [{'range': [0, 0.7], 'color': "red"},
                           {'range': [0.7, 0.9], 'color': "yellow"},
                           {'range': [0.9, 1], 'color': "lightgreen"}]}
        ),
        row=1, col=2
    )
    
    # Track performance comparison
    track_performance = {
        'Main IN': 0.85,
        'Main OUT': 0.78,
        'Loop': 0.72
    }
    
    fig.add_trace(
        go.Bar(x=list(track_performance.keys()), y=list(track_performance.values()),
               name='Track Performance', marker_color='lightblue'),
        row=2, col=1
    )
    
    # Overall metrics pie
    metrics_labels = ['Allocation Efficiency', 'Weather Robustness', 'Safety Score']
    metrics_values = [
        results.get('allocation_efficiency', 0.8),
        0.75,  # Weather robustness placeholder
        1 - violation_rate  # Safety score
    ]
    
    fig.add_trace(
        go.Pie(labels=metrics_labels, values=metrics_values, name="Overall Metrics"),
        row=2, col=2
    )
    
    fig.update_layout(height=600, title_text="Performance Dashboard")
    
    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

def create_dummy_performance_data():
    """Create dummy performance data for demonstration"""
    return {
        'allocation_efficiency': 0.8542,
        'constraint_violations': 0.0847,
        'test_loss': 2.1543,
        'individual_track_accuracy': {
            'main_in': 0.8234,
            'main_out': 0.7845,
            'loop': 0.7123
        },
        'weather_analysis': {
            'weather_feature_importance': {
                'weather_overall_severity': 0.85,
                'weather_speed_impact': 0.78,
                'weather_safety_impact': 0.72,
                'weather_precipitation': 0.65
            }
        }
    }

# Initialize components when app starts
initialize_components()

if __name__ == '__main__':
    # Create directories if they don't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("🚆 Weather-Aware Train Track Allocation System")
    print("=" * 60)
    print("🌐 Web interface starting...")
    print("📊 Features available:")
    print("   ✓ Single train prediction")
    print("   ✓ Weather impact analysis") 
    print("   ✓ Batch processing")
    print("   ✓ Performance dashboard")
    print("   ✓ REST API endpoints")
    print("=" * 60)
    print("🌍 Visit: http://localhost:8080")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=8080)
