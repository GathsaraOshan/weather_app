# ----- app.py -----
#
import json
import requests
import datetime
from flask import Flask, request, jsonify, render_template, Response
import os
import numpy as np
import io
import csv
from datetime import date, timedelta
import google.generativeai as genai

# --- SETUP AND CONFIGURATION ---
app = Flask(__name__)
PORT = 5000

# --- NEW: CONFIGURE GEMINI API ---
# IMPORTANT: Get your API key from Google AI Studio and paste it here
# For security, it's better to load this from an environment variable
GEMINI_API_KEY = "AIzaSyB5lEUpAZ3un0HYROUptKgqT3WYl8GbeV4"
try:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-2.5-flash')
except Exception as e:
    print(f"Error configuring Gemini: {e}. AI features will be disabled.")
    model = None


# --- NASA POWER API DATA FETCHING (Unchanged from your version) ---
def fetch_power_historical_data(lat, lon, month, day, start_year=2005):
    data_points = []
    current_year = datetime.datetime.now().year - 1
    parameters = "T2M_MAX,T2M_MIN,PRECTOTCORR,WS10M,RH2M"
    start_date = f"{start_year}{month:02d}{day:02d}"
    end_date = f"{current_year}{month:02d}{day:02d}"
    api_url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point?start={start_date}&end={end_date}&latitude={lat}&longitude={lon}&community=RE&parameters={parameters}&format=JSON")
    try:
        response = requests.get(api_url, timeout=30)
        response.raise_for_status()
        data = response.json()
        properties = data["properties"]["parameter"]
        dates = list(properties["T2M_MAX"].keys())
        for date_str in dates:
            if properties["T2M_MAX"][date_str] == -999:
                continue
            max_temp_f = properties["T2M_MAX"][date_str] * 9/5 + 32
            min_temp_f = properties["T2M_MIN"][date_str] * 9/5 + 32
            precip_in = properties["PRECTOTCORR"][date_str] / 25.4
            wind_mph = properties["WS10M"][date_str] * 2.237
            humidity = properties["RH2M"][date_str]
            data_points.append({"year": int(date_str[:4]), "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}", "maxTempF": round(
                max_temp_f, 1), "minTempF": round(min_temp_f, 1), "precipIn": round(precip_in, 2), "windMPH": round(wind_mph, 1), "humidityPct": round(humidity, 0)})
        data_points.sort(key=lambda x: x['year'])
        return data_points
    except Exception as e:
        print(f"❌ Could not fetch data for {month}/{day}. Error: {e}")
        return []

# --- ANALYSIS FUNCTIONS (All Unchanged from your version) ---


def calculate_time_of_day_analysis(historical_data, thresholds):
    total_points = len(historical_data)
    if total_points == 0:
        return {}
    counts = {"cool_morning": 0, "hot_afternoon": 0}
    for day_data in historical_data:
        if day_data["minTempF"] <= thresholds["cold"]:
            counts["cool_morning"] += 1
        if day_data["maxTempF"] >= thresholds["hot"]:
            counts["hot_afternoon"] += 1
    return {"cool_morning_prob": round((counts["cool_morning"] / total_points) * 100), "hot_afternoon_prob": round((counts["hot_afternoon"] / total_points) * 100)}


def calculate_analysis(historical_data, thresholds):
    total_days = len(historical_data)
    if total_days == 0:
        return {}
    counts = {"hot": 0, "cold": 0, "wet": 0, "windy": 0}
    for day_data in historical_data:
        if day_data["maxTempF"] >= thresholds["hot"]:
            counts["hot"] += 1
        if day_data["minTempF"] <= thresholds["cold"]:
            counts["cold"] += 1
        if day_data["precipIn"] >= thresholds["wet"]:
            counts["wet"] += 1
        if day_data["windMPH"] >= thresholds["windy"]:
            counts["windy"] += 1
    probabilities = {key: round((count / total_days) * 100)
                     for key, count in counts.items()}
    averages = {"avg_max_temp": round(sum(d['maxTempF'] for d in historical_data) / total_days, 1), "avg_min_temp": round(sum(d['minTempF'] for d in historical_data) / total_days, 1),
                "avg_precip": round(sum(d['precipIn'] for d in historical_data) / total_days, 2), "avg_wind": round(sum(d['windMPH'] for d in historical_data) / total_days, 1)}
    years = np.array(sorted(list(set(d['year'] for d in historical_data))))
    avg_temps_by_year = {year: [] for year in years}
    for day in historical_data:
        avg_temps_by_year[day['year']].append(day['maxTempF'])
    avg_temps = [np.mean(avg_temps_by_year[year]) for year in years]
    slope, intercept = np.polyfit(
        years, avg_temps, 1) if len(years) > 1 else (0, 0)
    trend_per_decade = round(slope * 10, 2)
    trends = {"temp_trend_per_decade": trend_per_decade, "trendline_start": round(slope * years[0] + intercept, 1) if len(years) > 0 else 0, "trendline_end": round(
        slope * years[-1] + intercept, 1) if len(years) > 0 else 0, "years": years.tolist(), "avg_temps": [round(t, 1) for t in avg_temps]}
    return {"probabilities": probabilities, "counts": counts, "total_days": total_days, "trends": trends, "averages": averages}


# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/calculate', methods=['POST'])
def handle_calculation():
    # This function is unchanged from the previous version
    try:
        data = request.json
        thresholds = {
            "hot": float(data.get('hot_temp')), "cold": float(data.get('cold_temp')),
            "wet": float(data.get('wet_precip')), "windy": float(data.get('windy_speed'))
        }
        month, day = int(data.get('month')), int(data.get('day'))

        locations = data.get('locations')
        is_comparison = isinstance(locations, list) and len(locations) == 2

        if is_comparison:
            results = {}
            for i, loc in enumerate(locations):
                num_days = int(data.get('num_days', 1))
                num_days = min(num_days, 7)
                start_date = date(2025, month, day)
                all_historical_data = []
                for j in range(num_days):
                    current_date = start_date + timedelta(days=j)
                    day_data = fetch_power_historical_data(
                        loc['lat'], loc['lon'], current_date.month, current_date.day)
                    if day_data:
                        all_historical_data.extend(day_data)

                if not all_historical_data:
                    return jsonify({"status": "error", "message": f"Could not get data for {loc.get('name', 'location')}"}), 404

                analysis = calculate_analysis(all_historical_data, thresholds)
                results[f'results_{"A" if i == 0 else "B"}'] = analysis
                results[f'location_{"A" if i == 0 else "B"}'] = loc.get(
                    'name', f'Location {i+1}')

            return jsonify({"status": "success", "data": results, "type": "comparison"})
        else:
            lat, lon = data.get('latitude'), data.get('longitude')
            num_days = int(data.get('num_days', 1))
            num_days = min(num_days, 7)
            start_date = date(2025, month, day)
            all_historical_data = []
            for i in range(num_days):
                current_date = start_date + timedelta(days=i)
                day_data = fetch_power_historical_data(
                    lat, lon, current_date.month, current_date.day)
                if day_data:
                    all_historical_data.extend(day_data)

            if not all_historical_data:
                return jsonify({"status": "error", "message": "Could not retrieve any NASA POWER data for the selected date range."}), 404

            analysis_results = calculate_analysis(
                all_historical_data, thresholds)

            if data.get('time_of_day_analysis'):
                analysis_results['time_of_day'] = calculate_time_of_day_analysis(
                    all_historical_data, thresholds)

            return jsonify({"status": "success", "message": f"Analysis complete on {analysis_results['total_days']} data points.", "data": analysis_results, "type": "single"})

    except Exception as e:
        print(f"ERROR: {e}")
        return jsonify({"status": "error", "message": f"An error occurred: {str(e)}."}), 500

# --- NEW: AI Advice Route ---


@app.route('/get-advice', methods=['POST'])
def get_advice():
    if not model or GEMINI_API_KEY == "YOUR_API_KEY_HERE":
        return jsonify({"advice": "AI advice is currently unavailable. Please configure the API key in app.py."})

    data = request.json
    weather_data = data.get('weather_data')
    activity_profile = data.get('activity_profile')
    is_comparison = data.get('is_comparison', False)

    prompt = ""

    # Define activity names for the prompt
    activity_names = {
        "beach_day": "Beach Day",
        "hiking": "Hiking Trip",
        "play_day": "Outdoor Play Day",
        "event": "Outdoor Event"
    }
    activity_name = activity_names.get(activity_profile, "activity")

    try:
        if is_comparison:
            # Prompt for comparing two locations
            prompt = f"""
            You are an expert travel and event planner. Your task is to provide a clear recommendation comparing two locations for a specific activity based on historical weather data.

            The user is planning a '{activity_name}' and is deciding between '{weather_data['location_A']}' and '{weather_data['location_B']}'.

            Here is the weather analysis:

            Location A: {weather_data['location_A']}
            - Chance of a "Hot" day: {weather_data['results_A']['probabilities']['hot']}%
            - Chance of a "Cold" day: {weather_data['results_A']['probabilities']['cold']}%
            - Chance of a "Rainy" day: {weather_data['results_A']['probabilities']['wet']}%
            - Chance of a "Windy" day: {weather_data['results_A']['probabilities']['windy']}%

            Location B: {weather_data['location_B']}
            - Chance of a "Hot" day: {weather_data['results_B']['probabilities']['hot']}%
            - Chance of a "Cold" day: {weather_data['results_B']['probabilities']['cold']}%
            - Chance of a "Rainy" day: {weather_data['results_B']['probabilities']['wet']}%
            - Chance of a "Windy" day: {weather_data['results_B']['probabilities']['windy']}%

            Based ONLY on this data, give a one-paragraph recommendation. Start by clearly stating which location is the better choice for the '{activity_name}' and why. Be decisive. For example, "For a Beach Day, Location B is the better choice because..."
            """
        else:
            # Prompt for a single location
            prompt = f"""
            You are an expert travel and event planner. Your task is to provide a clear, concise recommendation for a user based on historical weather data.

            The user is planning a '{activity_name}' in '{data.get("location_name")}'.

            Here is the historical weather analysis for that period:
            - Chance of a "Hot" day: {weather_data['probabilities']['hot']}%
            - Chance of a "Cold" day: {weather_data['probabilities']['cold']}%
            - Chance of a "Rainy" day: {weather_data['probabilities']['wet']}%
            - Chance of a "Windy" day: {weather_data['probabilities']['windy']}%

            Based ONLY on this data, give a one-paragraph recommendation. Start with a clear "Good idea.", "Fair idea.", "Risky idea.", or "Bad idea." and then briefly explain why in 2-3 sentences. Be encouraging but realistic. For example, if there's a high chance of rain, suggest having a backup plan.
            """

        response = model.generate_content(prompt)
        return jsonify({"advice": response.text})

    except Exception as e:
        print(f"Error generating AI advice: {e}")
        return jsonify({"advice": "Could not generate AI advice at this time."})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=True)
