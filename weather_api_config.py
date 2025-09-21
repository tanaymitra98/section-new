#!/usr/bin/env python3
"""
Weather API Configuration

Integrates with WeatherAPI.com for real-time weather data
"""

import os
import requests
from datetime import datetime
from typing import Dict, Optional, Tuple
import json

class WeatherAPIClient:
    """Client for WeatherAPI.com service"""
    
    def __init__(self):
        self.api_key = "d3e8848bf3794fec8d2225627252009"
        self.base_url = "https://api.weatherapi.com/v1"
        
    def get_current_weather(self, location: str = "Mumbai") -> Optional[Dict]:
        """
        Fetch current weather data for a location
        
        Args:
            location: City name or coordinates (lat,lon)
            
        Returns:
            Weather data dictionary or None if error
        """
        try:
            url = f"{self.base_url}/current.json"
            params = {
                "key": self.api_key,
                "q": location,
                "aqi": "yes"  # Include air quality
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_weather_data(data)
            else:
                print(f"Weather API error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error fetching weather data: {str(e)}")
            return None
    
    def get_forecast(self, location: str = "Mumbai", days: int = 3) -> Optional[Dict]:
        """
        Fetch weather forecast for a location
        
        Args:
            location: City name or coordinates
            days: Number of days (1-10)
            
        Returns:
            Forecast data dictionary or None if error
        """
        try:
            url = f"{self.base_url}/forecast.json"
            params = {
                "key": self.api_key,
                "q": location,
                "days": min(days, 10),
                "aqi": "yes",
                "alerts": "yes"
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_forecast_data(data)
            else:
                print(f"Weather API error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error fetching forecast: {str(e)}")
            return None
    
    def _parse_weather_data(self, data: Dict) -> Dict:
        """Parse WeatherAPI.com response to our format"""
        current = data.get('current', {})
        location = data.get('location', {})
        
        return {
            'location': {
                'name': location.get('name'),
                'region': location.get('region'),
                'country': location.get('country'),
                'lat': location.get('lat'),
                'lon': location.get('lon'),
                'localtime': location.get('localtime')
            },
            'weather': {
                'temperature_celsius': current.get('temp_c', 25),
                'temperature_fahrenheit': current.get('temp_f', 77),
                'feels_like_c': current.get('feelslike_c', 25),
                'humidity_percent': current.get('humidity', 60),
                'precipitation_mm': current.get('precip_mm', 0),
                'wind_speed_kmh': current.get('wind_kph', 10),
                'wind_direction': current.get('wind_dir', 'N'),
                'wind_degree': current.get('wind_degree', 0),
                'pressure_mb': current.get('pressure_mb', 1013),
                'visibility_km': current.get('vis_km', 10),
                'cloud_cover': current.get('cloud', 0),
                'uv_index': current.get('uv', 5),
                'condition': current.get('condition', {}).get('text', 'Clear'),
                'condition_code': current.get('condition', {}).get('code', 1000),
                'is_day': current.get('is_day', 1)
            },
            'air_quality': current.get('air_quality', {})
        }
    
    def _parse_forecast_data(self, data: Dict) -> Dict:
        """Parse forecast data from WeatherAPI.com"""
        forecast_days = data.get('forecast', {}).get('forecastday', [])
        alerts = data.get('alerts', {}).get('alert', [])
        
        parsed_forecast = []
        for day in forecast_days:
            day_data = day.get('day', {})
            parsed_forecast.append({
                'date': day.get('date'),
                'max_temp_c': day_data.get('maxtemp_c'),
                'min_temp_c': day_data.get('mintemp_c'),
                'avg_temp_c': day_data.get('avgtemp_c'),
                'max_wind_kph': day_data.get('maxwind_kph'),
                'total_precip_mm': day_data.get('totalprecip_mm'),
                'avg_visibility_km': day_data.get('avgvis_km'),
                'avg_humidity': day_data.get('avghumidity'),
                'chance_of_rain': day_data.get('daily_chance_of_rain'),
                'condition': day_data.get('condition', {}).get('text'),
                'uv': day_data.get('uv'),
                'hourly': self._parse_hourly_forecast(day.get('hour', []))
            })
        
        return {
            'location': self._parse_weather_data({'location': data.get('location', {}), 'current': {}})['location'],
            'forecast': parsed_forecast,
            'alerts': [{
                'headline': alert.get('headline'),
                'severity': alert.get('severity'),
                'urgency': alert.get('urgency'),
                'areas': alert.get('areas'),
                'category': alert.get('category'),
                'event': alert.get('event'),
                'note': alert.get('note'),
                'effective': alert.get('effective'),
                'expires': alert.get('expires'),
                'description': alert.get('desc'),
                'instruction': alert.get('instruction')
            } for alert in alerts]
        }
    
    def _parse_hourly_forecast(self, hourly_data: list) -> list:
        """Parse hourly forecast data"""
        parsed_hourly = []
        for hour in hourly_data:
            parsed_hourly.append({
                'time': hour.get('time'),
                'temp_c': hour.get('temp_c'),
                'humidity': hour.get('humidity'),
                'precip_mm': hour.get('precip_mm'),
                'wind_kph': hour.get('wind_kph'),
                'visibility_km': hour.get('vis_km'),
                'chance_of_rain': hour.get('chance_of_rain'),
                'condition': hour.get('condition', {}).get('text')
            })
        return parsed_hourly
    
    def get_weather_impact_for_trains(self, location: str = "Mumbai") -> Dict:
        """
        Get weather data formatted for train impact analysis
        
        Returns:
            Dictionary with weather features for train prediction
        """
        weather_data = self.get_current_weather(location)
        
        if not weather_data:
            # Return default values if API fails
            return {
                'weather_temperature': 25.0,
                'weather_humidity': 60.0,
                'weather_precipitation': 0.0,
                'weather_wind_speed': 10.0,
                'weather_visibility': 10.0,
                'weather_pressure': 1013.0,
                'weather_overall_severity': 0.1,
                'weather_speed_impact': 0.05,
                'weather_safety_impact': 0.05,
                'weather_capacity_impact': 0.05,
                'weather_delay_risk': 0.1,
                'weather_condition': 'Clear'
            }
        
        weather = weather_data['weather']
        
        # Calculate impact scores based on weather conditions
        speed_impact = self._calculate_speed_impact(weather)
        safety_impact = self._calculate_safety_impact(weather)
        capacity_impact = self._calculate_capacity_impact(weather)
        delay_risk = self._calculate_delay_risk(weather)
        overall_severity = (speed_impact + safety_impact + capacity_impact + delay_risk) / 4
        
        return {
            'weather_temperature': weather['temperature_celsius'],
            'weather_humidity': weather['humidity_percent'],
            'weather_precipitation': weather['precipitation_mm'],
            'weather_wind_speed': weather['wind_speed_kmh'],
            'weather_visibility': weather['visibility_km'],
            'weather_pressure': weather['pressure_mb'],
            'weather_overall_severity': overall_severity,
            'weather_speed_impact': speed_impact,
            'weather_safety_impact': safety_impact,
            'weather_capacity_impact': capacity_impact,
            'weather_delay_risk': delay_risk,
            'weather_condition': weather['condition']
        }
    
    def _calculate_speed_impact(self, weather: Dict) -> float:
        """Calculate speed impact score (0-1)"""
        impact = 0.0
        
        # Temperature impact
        temp = weather.get('temperature_celsius', 25)
        if temp < -20 or temp > 45:
            impact += 0.4
        elif temp < 0 or temp > 40:
            impact += 0.2
        
        # Precipitation impact
        precip = weather.get('precipitation_mm', 0)
        if precip > 25:
            impact += 0.5
        elif precip > 10:
            impact += 0.3
        elif precip > 5:
            impact += 0.1
        
        # Wind impact
        wind = weather.get('wind_speed_kmh', 0)
        if wind > 80:
            impact += 0.4
        elif wind > 50:
            impact += 0.2
        
        # Visibility impact
        visibility = weather.get('visibility_km', 10)
        if visibility < 1:
            impact += 0.3
        elif visibility < 2:
            impact += 0.2
        elif visibility < 5:
            impact += 0.1
        
        return min(impact, 1.0)
    
    def _calculate_safety_impact(self, weather: Dict) -> float:
        """Calculate safety impact score (0-1)"""
        impact = 0.0
        
        # Visibility is critical for safety
        visibility = weather.get('visibility_km', 10)
        if visibility < 0.5:
            impact += 0.5
        elif visibility < 1:
            impact += 0.3
        elif visibility < 2:
            impact += 0.2
        
        # Wind safety impact
        wind = weather.get('wind_speed_kmh', 0)
        if wind > 60:
            impact += 0.3
        elif wind > 40:
            impact += 0.15
        
        # Precipitation safety impact
        precip = weather.get('precipitation_mm', 0)
        if precip > 20:
            impact += 0.3
        elif precip > 10:
            impact += 0.15
        
        return min(impact, 1.0)
    
    def _calculate_capacity_impact(self, weather: Dict) -> float:
        """Calculate capacity impact score (0-1)"""
        impact = 0.0
        
        # Extreme temperatures affect passenger capacity
        temp = weather.get('temperature_celsius', 25)
        if temp < -10 or temp > 40:
            impact += 0.2
        
        # Heavy rain affects loading/unloading
        precip = weather.get('precipitation_mm', 0)
        if precip > 15:
            impact += 0.2
        
        # Poor visibility affects platform operations
        visibility = weather.get('visibility_km', 10)
        if visibility < 2:
            impact += 0.2
        
        return min(impact, 1.0)
    
    def _calculate_delay_risk(self, weather: Dict) -> float:
        """Calculate delay risk score (0-1)"""
        # Combination of all weather factors
        speed_impact = self._calculate_speed_impact(weather)
        safety_impact = self._calculate_safety_impact(weather)
        
        # Base delay risk on speed and safety impacts
        delay_risk = (speed_impact * 0.6 + safety_impact * 0.4)
        
        # Additional delay for extreme conditions
        if weather.get('precipitation_mm', 0) > 30:
            delay_risk += 0.2
        if weather.get('wind_speed_kmh', 0) > 70:
            delay_risk += 0.2
        if weather.get('visibility_km', 10) < 1:
            delay_risk += 0.2
        
        return min(delay_risk, 1.0)


# Test the API client
if __name__ == "__main__":
    client = WeatherAPIClient()
    
    print("Testing WeatherAPI.com integration...")
    print("=" * 60)
    
    # Test current weather
    current = client.get_current_weather("Mumbai")
    if current:
        print("Current Weather in Mumbai:")
        print(f"  Temperature: {current['weather']['temperature_celsius']}°C")
        print(f"  Condition: {current['weather']['condition']}")
        print(f"  Humidity: {current['weather']['humidity_percent']}%")
        print(f"  Wind Speed: {current['weather']['wind_speed_kmh']} km/h")
        print(f"  Visibility: {current['weather']['visibility_km']} km")
        print()
    
    # Test train impact analysis
    impact = client.get_weather_impact_for_trains("Mumbai")
    print("Weather Impact for Trains:")
    print(f"  Overall Severity: {impact['weather_overall_severity']:.2%}")
    print(f"  Speed Impact: {impact['weather_speed_impact']:.2%}")
    print(f"  Safety Impact: {impact['weather_safety_impact']:.2%}")
    print(f"  Delay Risk: {impact['weather_delay_risk']:.2%}")
    print()
    
    # Test forecast
    forecast = client.get_forecast("Mumbai", days=3)
    if forecast:
        print("3-Day Forecast:")
        for day in forecast['forecast'][:3]:
            print(f"  {day['date']}: {day['condition']} "
                  f"({day['min_temp_c']}-{day['max_temp_c']}°C), "
                  f"Rain: {day['chance_of_rain']}%")