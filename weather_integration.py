#!/usr/bin/env python3
"""
Weather Integration Module for Train Track Allocation

This module handles weather data integration and weather-based predictions
that affect train operations, track allocation decisions, and safety requirements.

Weather factors considered:
- Temperature extremes affecting rail expansion/contraction
- Precipitation affecting braking distances and speeds
- Wind affecting high-speed train operations
- Visibility affecting signal operations
- Seasonal patterns affecting demand
"""

import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
import asyncio
import aiohttp

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class WeatherConditions:
    """Data class for weather conditions"""
    timestamp: datetime
    temperature_celsius: float
    humidity_percent: float
    precipitation_mm: float
    wind_speed_kmh: float
    wind_direction_degrees: float
    visibility_km: float
    weather_code: str  # Clear, Cloudy, Rainy, Snowy, Foggy, etc.
    pressure_hpa: float
    uv_index: float

class WeatherDataProvider:
    """
    Interface for weather data providers
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        
    def get_current_weather(self, latitude: float, longitude: float) -> WeatherConditions:
        """Get current weather conditions"""
        raise NotImplementedError
        
    def get_weather_forecast(self, latitude: float, longitude: float, 
                           hours_ahead: int = 24) -> List[WeatherConditions]:
        """Get weather forecast"""
        raise NotImplementedError

class OpenWeatherMapProvider(WeatherDataProvider):
    """
    OpenWeatherMap API integration
    """
    
    def __init__(self, api_key: str):
        super().__init__(api_key)
        self.base_url = "http://api.openweathermap.org/data/2.5"
        
    def get_current_weather(self, latitude: float, longitude: float) -> WeatherConditions:
        """Get current weather from OpenWeatherMap"""
        try:
            url = f"{self.base_url}/weather"
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': self.api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            return WeatherConditions(
                timestamp=datetime.now(),
                temperature_celsius=data['main']['temp'],
                humidity_percent=data['main']['humidity'],
                precipitation_mm=data.get('rain', {}).get('1h', 0) + data.get('snow', {}).get('1h', 0),
                wind_speed_kmh=data['wind']['speed'] * 3.6,  # Convert m/s to km/h
                wind_direction_degrees=data['wind'].get('deg', 0),
                visibility_km=data.get('visibility', 10000) / 1000,  # Convert m to km
                weather_code=data['weather'][0]['main'],
                pressure_hpa=data['main']['pressure'],
                uv_index=0.0  # Not available in current weather API
            )
            
        except Exception as e:
            logger.error(f"Error fetching current weather: {e}")
            return self._get_default_weather()
    
    def get_weather_forecast(self, latitude: float, longitude: float, 
                           hours_ahead: int = 24) -> List[WeatherConditions]:
        """Get weather forecast from OpenWeatherMap"""
        try:
            url = f"{self.base_url}/forecast"
            params = {
                'lat': latitude,
                'lon': longitude,
                'appid': self.api_key,
                'units': 'metric'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            forecasts = []
            for item in data['list'][:hours_ahead//3]:  # 3-hour intervals
                forecast_time = datetime.fromtimestamp(item['dt'])
                
                forecasts.append(WeatherConditions(
                    timestamp=forecast_time,
                    temperature_celsius=item['main']['temp'],
                    humidity_percent=item['main']['humidity'],
                    precipitation_mm=item.get('rain', {}).get('3h', 0) + item.get('snow', {}).get('3h', 0),
                    wind_speed_kmh=item['wind']['speed'] * 3.6,
                    wind_direction_degrees=item['wind'].get('deg', 0),
                    visibility_km=item.get('visibility', 10000) / 1000,
                    weather_code=item['weather'][0]['main'],
                    pressure_hpa=item['main']['pressure'],
                    uv_index=0.0
                ))
            
            return forecasts
            
        except Exception as e:
            logger.error(f"Error fetching weather forecast: {e}")
            return [self._get_default_weather()]
    
    def _get_default_weather(self) -> WeatherConditions:
        """Return default weather conditions when API fails"""
        return WeatherConditions(
            timestamp=datetime.now(),
            temperature_celsius=20.0,
            humidity_percent=60.0,
            precipitation_mm=0.0,
            wind_speed_kmh=10.0,
            wind_direction_degrees=180.0,
            visibility_km=10.0,
            weather_code='Clear',
            pressure_hpa=1013.25,
            uv_index=5.0
        )

class WeatherImpactAnalyzer:
    """
    Analyzes weather impact on train operations
    """
    
    def __init__(self):
        # Weather impact thresholds
        self.temperature_thresholds = {
            'extreme_cold': -20,  # °C
            'cold': 0,
            'optimal_min': 10,
            'optimal_max': 30,
            'hot': 40,
            'extreme_hot': 45
        }
        
        self.precipitation_thresholds = {
            'light': 2.5,    # mm/h
            'moderate': 10.0,
            'heavy': 50.0,
            'extreme': 100.0
        }
        
        self.wind_thresholds = {
            'calm': 10,      # km/h
            'moderate': 30,
            'strong': 60,
            'extreme': 100
        }
        
        self.visibility_thresholds = {
            'excellent': 10.0,  # km
            'good': 5.0,
            'moderate': 2.0,
            'poor': 1.0,
            'very_poor': 0.5
        }
    
    def calculate_weather_impact_score(self, weather: WeatherConditions) -> Dict[str, float]:
        """
        Calculate weather impact scores for different operational aspects
        Returns scores between 0 (no impact) and 1 (maximum impact)
        """
        impact_scores = {
            'speed_impact': self._calculate_speed_impact(weather),
            'safety_impact': self._calculate_safety_impact(weather),
            'capacity_impact': self._calculate_capacity_impact(weather),
            'delay_risk': self._calculate_delay_risk(weather),
            'maintenance_risk': self._calculate_maintenance_risk(weather)
        }
        
        # Overall weather severity score
        impact_scores['overall_severity'] = np.mean(list(impact_scores.values()))
        
        return impact_scores
    
    def _calculate_speed_impact(self, weather: WeatherConditions) -> float:
        """Calculate impact on train speeds"""
        impact = 0.0
        
        # Temperature impact
        if weather.temperature_celsius < self.temperature_thresholds['extreme_cold']:
            impact += 0.3
        elif weather.temperature_celsius < self.temperature_thresholds['cold']:
            impact += 0.1
        elif weather.temperature_celsius > self.temperature_thresholds['extreme_hot']:
            impact += 0.4
        elif weather.temperature_celsius > self.temperature_thresholds['hot']:
            impact += 0.2
        
        # Precipitation impact
        if weather.precipitation_mm > self.precipitation_thresholds['extreme']:
            impact += 0.5
        elif weather.precipitation_mm > self.precipitation_thresholds['heavy']:
            impact += 0.3
        elif weather.precipitation_mm > self.precipitation_thresholds['moderate']:
            impact += 0.1
        
        # Wind impact (especially for high-speed trains)
        if weather.wind_speed_kmh > self.wind_thresholds['extreme']:
            impact += 0.4
        elif weather.wind_speed_kmh > self.wind_thresholds['strong']:
            impact += 0.2
        
        # Visibility impact
        if weather.visibility_km < self.visibility_thresholds['very_poor']:
            impact += 0.3
        elif weather.visibility_km < self.visibility_thresholds['poor']:
            impact += 0.2
        elif weather.visibility_km < self.visibility_thresholds['moderate']:
            impact += 0.1
        
        return min(1.0, impact)
    
    def _calculate_safety_impact(self, weather: WeatherConditions) -> float:
        """Calculate impact on safety requirements"""
        impact = 0.0
        
        # Weather codes that significantly impact safety
        high_risk_weather = ['Thunderstorm', 'Snow', 'Fog', 'Mist']
        if weather.weather_code in high_risk_weather:
            impact += 0.3
        
        # Low visibility
        if weather.visibility_km < self.visibility_thresholds['poor']:
            impact += 0.4
        elif weather.visibility_km < self.visibility_thresholds['moderate']:
            impact += 0.2
        
        # Strong winds
        if weather.wind_speed_kmh > self.wind_thresholds['strong']:
            impact += 0.3
        
        # Heavy precipitation
        if weather.precipitation_mm > self.precipitation_thresholds['heavy']:
            impact += 0.3
        
        return min(1.0, impact)
    
    def _calculate_capacity_impact(self, weather: WeatherConditions) -> float:
        """Calculate impact on track capacity"""
        impact = 0.0
        
        # Adverse weather reduces effective capacity due to increased headways
        if weather.precipitation_mm > self.precipitation_thresholds['moderate']:
            impact += 0.2
        
        if weather.visibility_km < self.visibility_thresholds['moderate']:
            impact += 0.3
        
        if weather.wind_speed_kmh > self.wind_thresholds['strong']:
            impact += 0.2
        
        # Extreme temperatures affect infrastructure
        if (weather.temperature_celsius < self.temperature_thresholds['extreme_cold'] or 
            weather.temperature_celsius > self.temperature_thresholds['extreme_hot']):
            impact += 0.2
        
        return min(1.0, impact)
    
    def _calculate_delay_risk(self, weather: WeatherConditions) -> float:
        """Calculate risk of weather-related delays"""
        risk = 0.0
        
        # Historical correlation between weather and delays
        severe_weather = ['Thunderstorm', 'Snow', 'Fog']
        if weather.weather_code in severe_weather:
            risk += 0.4
        
        if weather.precipitation_mm > self.precipitation_thresholds['heavy']:
            risk += 0.3
        elif weather.precipitation_mm > self.precipitation_thresholds['moderate']:
            risk += 0.1
        
        if weather.visibility_km < self.visibility_thresholds['poor']:
            risk += 0.3
        
        if weather.wind_speed_kmh > self.wind_thresholds['extreme']:
            risk += 0.4
        
        return min(1.0, risk)
    
    def _calculate_maintenance_risk(self, weather: WeatherConditions) -> float:
        """Calculate risk of weather-related maintenance issues"""
        risk = 0.0
        
        # Temperature extremes
        if (weather.temperature_celsius < self.temperature_thresholds['extreme_cold'] or 
            weather.temperature_celsius > self.temperature_thresholds['extreme_hot']):
            risk += 0.3
        
        # Heavy precipitation can cause flooding, erosion
        if weather.precipitation_mm > self.precipitation_thresholds['extreme']:
            risk += 0.4
        elif weather.precipitation_mm > self.precipitation_thresholds['heavy']:
            risk += 0.2
        
        # Strong winds can damage infrastructure
        if weather.wind_speed_kmh > self.wind_thresholds['extreme']:
            risk += 0.3
        
        return min(1.0, risk)
    
    def get_operational_recommendations(self, weather: WeatherConditions) -> List[str]:
        """Generate operational recommendations based on weather"""
        recommendations = []
        impact_scores = self.calculate_weather_impact_score(weather)
        
        if impact_scores['speed_impact'] > 0.3:
            recommendations.append("Consider reduced speed limits due to weather conditions")
        
        if impact_scores['safety_impact'] > 0.4:
            recommendations.append("Implement enhanced safety protocols and increased headway buffers")
        
        if impact_scores['capacity_impact'] > 0.3:
            recommendations.append("Expect reduced track capacity - prioritize high-priority trains")
        
        if impact_scores['delay_risk'] > 0.4:
            recommendations.append("High delay risk - consider schedule adjustments and passenger notifications")
        
        if weather.precipitation_mm > self.precipitation_thresholds['heavy']:
            recommendations.append("Heavy precipitation detected - monitor for flooding and reduce speeds")
        
        if weather.visibility_km < self.visibility_thresholds['moderate']:
            recommendations.append("Low visibility conditions - implement fog protocols")
        
        if weather.wind_speed_kmh > self.wind_thresholds['strong']:
            recommendations.append("Strong winds detected - restrict high-speed operations")
        
        if (weather.temperature_celsius < self.temperature_thresholds['cold'] or 
            weather.temperature_celsius > self.temperature_thresholds['hot']):
            recommendations.append("Temperature extremes - monitor rail conditions and adjust operations")
        
        return recommendations

class WeatherFeatureExtractor:
    """
    Extract weather-based features for machine learning model
    """
    
    def __init__(self, weather_provider: WeatherDataProvider, analyzer: WeatherImpactAnalyzer):
        self.weather_provider = weather_provider
        self.analyzer = analyzer
    
    def extract_weather_features(self, train_data: pd.DataFrame, 
                                station_coordinates: Tuple[float, float]) -> pd.DataFrame:
        """
        Extract weather features for train data
        
        Args:
            train_data: DataFrame with train information including arrival_time
            station_coordinates: (latitude, longitude) of the station
        """
        enhanced_data = train_data.copy()
        
        # Get unique arrival times to minimize API calls
        unique_times = train_data['arrival_time'].dt.floor('H').unique()
        weather_cache = {}
        
        for arrival_time in unique_times:
            try:
                # In practice, you'd get historical weather data for training
                # and forecast data for real-time prediction
                current_weather = self.weather_provider.get_current_weather(
                    station_coordinates[0], station_coordinates[1]
                )
                weather_cache[arrival_time] = current_weather
            except Exception as e:
                logger.error(f"Error getting weather for {arrival_time}: {e}")
                # Use default weather
                weather_cache[arrival_time] = WeatherConditions(
                    timestamp=arrival_time,
                    temperature_celsius=20.0,
                    humidity_percent=60.0,
                    precipitation_mm=0.0,
                    wind_speed_kmh=10.0,
                    wind_direction_degrees=180.0,
                    visibility_km=10.0,
                    weather_code='Clear',
                    pressure_hpa=1013.25,
                    uv_index=5.0
                )
        
        # Extract features for each train
        weather_features = []
        
        for _, row in train_data.iterrows():
            arrival_time_hour = row['arrival_time'].floor('H')
            weather = weather_cache.get(arrival_time_hour, list(weather_cache.values())[0])
            
            # Calculate weather impact scores
            impact_scores = self.analyzer.calculate_weather_impact_score(weather)
            
            # Create weather feature vector
            features = {
                # Raw weather data
                'weather_temperature': weather.temperature_celsius,
                'weather_humidity': weather.humidity_percent,
                'weather_precipitation': weather.precipitation_mm,
                'weather_wind_speed': weather.wind_speed_kmh,
                'weather_visibility': weather.visibility_km,
                'weather_pressure': weather.pressure_hpa,
                
                # Weather impact scores
                'weather_speed_impact': impact_scores['speed_impact'],
                'weather_safety_impact': impact_scores['safety_impact'],
                'weather_capacity_impact': impact_scores['capacity_impact'],
                'weather_delay_risk': impact_scores['delay_risk'],
                'weather_overall_severity': impact_scores['overall_severity'],
                
                # Categorical weather encoding
                'weather_is_clear': 1 if weather.weather_code == 'Clear' else 0,
                'weather_is_cloudy': 1 if weather.weather_code == 'Clouds' else 0,
                'weather_is_rainy': 1 if weather.weather_code == 'Rain' else 0,
                'weather_is_snowy': 1 if weather.weather_code == 'Snow' else 0,
                'weather_is_foggy': 1 if weather.weather_code in ['Fog', 'Mist'] else 0,
                'weather_is_stormy': 1 if weather.weather_code == 'Thunderstorm' else 0,
                
                # Seasonal and temporal features
                'weather_season': self._get_season(row['arrival_time']),
                'weather_is_weekend': 1 if row['arrival_time'].weekday() >= 5 else 0,
                'weather_hour': row['arrival_time'].hour,
            }
            
            weather_features.append(features)
        
        # Convert to DataFrame and merge
        weather_df = pd.DataFrame(weather_features)
        enhanced_data = pd.concat([enhanced_data.reset_index(drop=True), 
                                 weather_df.reset_index(drop=True)], axis=1)
        
        return enhanced_data
    
    def _get_season(self, date: datetime) -> int:
        """Get season as integer (0=Spring, 1=Summer, 2=Fall, 3=Winter)"""
        month = date.month
        if month in [3, 4, 5]:
            return 0  # Spring
        elif month in [6, 7, 8]:
            return 1  # Summer
        elif month in [9, 10, 11]:
            return 2  # Fall
        else:
            return 3  # Winter

class WeatherAwareTrackAllocator:
    """
    Enhanced track allocator that considers weather conditions
    """
    
    def __init__(self, base_allocator, weather_analyzer: WeatherImpactAnalyzer):
        self.base_allocator = base_allocator
        self.weather_analyzer = weather_analyzer
    
    def adjust_allocation_for_weather(self, allocations: pd.DataFrame, 
                                    weather_conditions: List[WeatherConditions]) -> pd.DataFrame:
        """
        Adjust track allocations based on weather conditions
        """
        adjusted_allocations = allocations.copy()
        
        for i, weather in enumerate(weather_conditions):
            if i >= len(adjusted_allocations):
                break
                
            impact_scores = self.weather_analyzer.calculate_weather_impact_score(weather)
            
            # Adjust based on weather severity
            if impact_scores['overall_severity'] > 0.5:
                # Severe weather - prioritize safer allocations
                adjusted_allocations.loc[i] = self._apply_severe_weather_adjustments(
                    adjusted_allocations.loc[i], impact_scores
                )
            elif impact_scores['overall_severity'] > 0.3:
                # Moderate weather - apply minor adjustments
                adjusted_allocations.loc[i] = self._apply_moderate_weather_adjustments(
                    adjusted_allocations.loc[i], impact_scores
                )
        
        return adjusted_allocations
    
    def _apply_severe_weather_adjustments(self, allocation: pd.Series, 
                                        impact_scores: Dict[str, float]) -> pd.Series:
        """Apply adjustments for severe weather conditions"""
        
        # Increase dwell times for safety
        if 'dwell_time_min' in allocation:
            allocation['dwell_time_min'] *= (1 + impact_scores['safety_impact'] * 0.5)
        
        # Increase headway buffers
        if 'headway_buffer_min' in allocation:
            allocation['headway_buffer_min'] *= (1 + impact_scores['capacity_impact'] * 0.3)
        
        # Prefer tracks with better protection/coverage
        # This would depend on specific station infrastructure
        
        return allocation
    
    def _apply_moderate_weather_adjustments(self, allocation: pd.Series, 
                                          impact_scores: Dict[str, float]) -> pd.Series:
        """Apply adjustments for moderate weather conditions"""
        
        # Minor increases in buffer times
        if 'headway_buffer_min' in allocation:
            allocation['headway_buffer_min'] *= (1 + impact_scores['delay_risk'] * 0.1)
        
        return allocation

# Sample weather data generator for testing
def generate_sample_weather_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generate sample weather data for testing"""
    np.random.seed(42)
    
    # Generate realistic weather patterns
    base_temp = 20 + 10 * np.sin(np.arange(n_samples) * 2 * np.pi / 365)  # Seasonal variation
    
    weather_data = {
        'timestamp': pd.date_range('2024-01-01', periods=n_samples, freq='h'),
        'temperature_celsius': base_temp + np.random.normal(0, 5, n_samples),
        'humidity_percent': np.random.normal(60, 15, n_samples).clip(20, 100),
        'precipitation_mm': np.random.exponential(0.5, n_samples).clip(0, 50),
        'wind_speed_kmh': np.random.gamma(2, 5, n_samples).clip(0, 100),
        'wind_direction_degrees': np.random.uniform(0, 360, n_samples),
        'visibility_km': 10 - np.random.exponential(1, n_samples).clip(0, 9),
        'pressure_hpa': np.random.normal(1013, 10, n_samples),
    }
    
    # Generate weather codes based on conditions
    weather_codes = []
    for i in range(n_samples):
        if weather_data['precipitation_mm'][i] > 10:
            if weather_data['temperature_celsius'][i] < 2:
                weather_codes.append('Snow')
            else:
                weather_codes.append('Rain')
        elif weather_data['visibility_km'][i] < 2:
            weather_codes.append('Fog')
        elif weather_data['wind_speed_kmh'][i] > 50:
            weather_codes.append('Thunderstorm')
        elif np.random.random() > 0.7:
            weather_codes.append('Clouds')
        else:
            weather_codes.append('Clear')
    
    weather_data['weather_code'] = weather_codes
    
    return pd.DataFrame(weather_data)

# Example usage and testing
if __name__ == "__main__":
    # Test weather impact analyzer
    analyzer = WeatherImpactAnalyzer()
    
    # Test with different weather conditions
    test_conditions = [
        WeatherConditions(datetime.now(), 25, 60, 0, 10, 180, 10, 'Clear', 1013, 5),
        WeatherConditions(datetime.now(), -5, 80, 20, 40, 180, 2, 'Snow', 1000, 0),
        WeatherConditions(datetime.now(), 35, 40, 0, 60, 180, 15, 'Clear', 1020, 8),
    ]
    
    for i, weather in enumerate(test_conditions):
        print(f"\nWeather Test {i+1}:")
        print(f"Conditions: {weather.weather_code}, {weather.temperature_celsius}°C, {weather.precipitation_mm}mm")
        
        impact = analyzer.calculate_weather_impact_score(weather)
        print(f"Impact scores: {impact}")
        
        recommendations = analyzer.get_operational_recommendations(weather)
        print(f"Recommendations: {recommendations}")
    
    # Test sample weather data generation
    sample_data = generate_sample_weather_data(100)
    print(f"\nGenerated {len(sample_data)} sample weather records")
    print(f"Temperature range: {sample_data['temperature_celsius'].min():.1f} to {sample_data['temperature_celsius'].max():.1f}°C")
    print(f"Weather codes: {sample_data['weather_code'].unique()}")