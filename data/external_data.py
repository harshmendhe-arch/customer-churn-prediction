# generate_external_data.py

import pandas as pd
import numpy as np
import random
import os

os.makedirs('data/external', exist_ok=True)

np.random.seed(42)

# ======================
# DEMOGRAPHIC DATA (Census-like)
# ======================

def generate_demographic_data():
    """Generate external demographic/census data by location"""
    
    locations = [
        'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
        'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'Austin'
    ]
    
    data = {
        'location': locations,
        'population': [8400000, 4000000, 2700000, 2300000, 1700000,
                       1600000, 1500000, 1400000, 1300000, 1000000],
        'median_income': [67000, 62000, 58000, 52000, 54000,
                          48000, 50000, 72000, 56000, 68000],
        'median_age': [36, 35, 34, 33, 37, 34, 33, 35, 33, 32],
        'education_bachelors_pct': [38, 33, 36, 31, 28, 28, 25, 42, 32, 47],
        'unemployment_rate': [5.2, 4.8, 5.5, 5.0, 4.5, 6.0, 4.8, 4.2, 4.0, 3.5],
        'cost_of_living_index': [187, 166, 107, 96, 100, 102, 91, 146, 104, 112],
        'internet_penetration_pct': [85, 88, 82, 78, 80, 76, 75, 86, 82, 90],
        'smartphone_usage_pct': [88, 91, 85, 82, 83, 80, 79, 89, 85, 92]
    }
    
    return pd.DataFrame(data)

# ======================
# COMPETITOR DATA
# ======================

def generate_competitor_data():
    """Generate competitor market data"""
    
    data = {
        'competitor_id': ['COMP_001', 'COMP_002', 'COMP_003', 'COMP_004', 'COMP_005'],
        'competitor_name': ['CompanyA', 'CompanyB', 'CompanyC', 'CompanyD', 'CompanyE'],
        'market_share_pct': [25.5, 20.3, 18.7, 15.2, 10.1],
        'avg_price_index': [100, 95, 105, 90, 110],
        'customer_satisfaction': [4.2, 4.0, 4.5, 3.8, 4.3],
        'brand_awareness_pct': [85, 75, 70, 60, 55],
        'digital_presence_score': [8.5, 7.2, 9.0, 6.5, 8.8],
        'promotion_intensity': ['High', 'Medium', 'Low', 'High', 'Medium']
    }
    
    return pd.DataFrame(data)

# ======================
# MARKET TRENDS DATA
# ======================

def generate_market_trends():
    """Generate market trends data"""
    
    months = pd.date_range(start='2023-01-01', end='2024-12-01', freq='MS')
    
    data = {
        'month': months,
        'industry_growth_rate': np.random.uniform(2, 8, len(months)).round(2),
        'consumer_confidence_index': np.random.uniform(95, 110, len(months)).round(2),
        'digital_adoption_rate': np.linspace(72, 85, len(months)).round(2),
        'avg_customer_acquisition_cost': np.random.uniform(25, 50, len(months)).round(2),
        'avg_customer_lifetime_value': np.random.uniform(200, 400, len(months)).round(2),
        'industry_churn_rate': np.random.uniform(15, 25, len(months)).round(2),
        'marketing_spend_index': np.random.uniform(90, 120, len(months)).round(2),
        'seasonality_factor': [1.0, 0.9, 1.0, 1.1, 1.0, 0.95, 0.9, 0.85, 1.0, 1.1, 1.3, 1.5] * 2
    }
    
    return pd.DataFrame(data)

# ======================
# ECONOMIC INDICATORS
# ======================

def generate_economic_data():
    """Generate economic indicator data"""
    
    months = pd.date_range(start='2023-01-01', end='2024-12-01', freq='MS')
    
    data = {
        'month': months,
        'inflation_rate': np.random.uniform(2.5, 5.5, len(months)).round(2),
        'interest_rate': np.linspace(4.5, 5.5, len(months)).round(2),
        'gdp_growth': np.random.uniform(1.5, 3.5, len(months)).round(2),
        'retail_sales_index': np.random.uniform(98, 108, len(months)).round(2),
        'consumer_spending_index': np.random.uniform(100, 115, len(months)).round(2),
        'ecommerce_growth_rate': np.random.uniform(8, 15, len(months)).round(2)
    }
    
    return pd.DataFrame(data)

# ======================
# SOCIAL MEDIA TRENDS
# ======================

def generate_social_media_data():
    """Generate social media sentiment and trends data"""
    
    weeks = pd.date_range(start='2024-01-01', end='2024-12-31', freq='W')
    
    data = {
        'week': weeks,
        'brand_mentions': np.random.randint(500, 5000, len(weeks)),
        'positive_sentiment_pct': np.random.uniform(55, 80, len(weeks)).round(2),
        'negative_sentiment_pct': np.random.uniform(5, 20, len(weeks)).round(2),
        'neutral_sentiment_pct': np.random.uniform(15, 30, len(weeks)).round(2),
        'engagement_rate': np.random.uniform(2, 8, len(weeks)).round(2),
        'share_of_voice': np.random.uniform(15, 35, len(weeks)).round(2),
        'trending_topics': [random.choice([
            'product_launch', 'sale', 'customer_service', 'innovation',
            'sustainability', 'partnership', 'event', 'general'
        ]) for _ in range(len(weeks))],
        'influencer_mentions': np.random.randint(10, 200, len(weeks))
    }
    
    return pd.DataFrame(data)

# ======================
# HOLIDAY/EVENTS CALENDAR
# ======================

def generate_events_data():
    """Generate marketing events and holidays data"""
    
    data = {
        'event_date': [
            '2024-01-01', '2024-02-14', '2024-03-17', '2024-04-01',
            '2024-05-12', '2024-05-27', '2024-06-16', '2024-07-04',
            '2024-09-02', '2024-10-31', '2024-11-28', '2024-11-29',
            '2024-12-02', '2024-12-25', '2024-12-26', '2024-12-31'
        ],
        'event_name': [
            'New Year', 'Valentines Day', 'St Patricks Day', 'April Fools',
            'Mothers Day', 'Memorial Day', 'Fathers Day', 'Independence Day',
            'Labor Day', 'Halloween', 'Thanksgiving', 'Black Friday',
            'Cyber Monday', 'Christmas', 'Boxing Day', 'New Years Eve'
        ],
        'marketing_impact': [
            'High', 'High', 'Medium', 'Low',
            'High', 'Medium', 'High', 'Medium',
            'Medium', 'High', 'High', 'Very High',
            'Very High', 'Very High', 'High', 'High'
        ],
        'expected_traffic_increase_pct': [
            30, 45, 15, 10, 40, 20, 35, 25, 20, 50, 60, 150, 180, 80, 60, 40
        ],
        'campaign_recommended': [
            True, True, True, False, True, True, True, True,
            True, True, True, True, True, True, True, True
        ]
    }
    
    return pd.DataFrame(data)

# ======================
# WEATHER DATA (Optional Factor)
# ======================

def generate_weather_data():
    """Generate weather data by location and month"""
    
    locations = [
        'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
        'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'Austin'
    ]
    
    months = list(range(1, 13))
    
    records = []
    for loc in locations:
        for month in months:
            records.append({
                'location': loc,
                'month': month,
                'avg_temperature_f': random.randint(30, 95),
                'avg_precipitation_inches': round(random.uniform(0, 6), 2),
                'sunny_days': random.randint(10, 28),
                'weather_impact_on_shopping': random.choice(['Positive', 'Neutral', 'Negative'])
            })
    
    return pd.DataFrame(records)


# ======================
# GENERATE AND SAVE EXTERNAL DATA
# ======================

print("Generating external data...")

demographic_data = generate_demographic_data()
competitor_data = generate_competitor_data()
market_trends = generate_market_trends()
economic_data = generate_economic_data()
social_media_data = generate_social_media_data()
events_data = generate_events_data()
weather_data = generate_weather_data()

# Save external data
demographic_data.to_csv('data/external/demographic_census.csv', index=False)
competitor_data.to_csv('data/external/competitor_analysis.csv', index=False)
market_trends.to_csv('data/external/market_trends.csv', index=False)
economic_data.to_csv('data/external/economic_indicators.csv', index=False)
social_media_data.to_csv('data/external/social_media_trends.csv', index=False)
events_data.to_csv('data/external/marketing_events_calendar.csv', index=False)
weather_data.to_csv('data/external/weather_by_location.csv', index=False)

print("External data saved to 'data/external/' directory")
print("\nGenerated files:")
print("- demographic_census.csv")
print("- competitor_analysis.csv")
print("- market_trends.csv")
print("- economic_indicators.csv")
print("- social_media_trends.csv")
print("- marketing_events_calendar.csv")
print("- weather_by_location.csv")