# generate_raw_data.py

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

# Create directories
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('data/external', exist_ok=True)

# Set seed for reproducibility
np.random.seed(42)

# Number of customers
n_customers = 5000

# ======================
# RAW CUSTOMER DATA
# ======================

def generate_raw_customer_data(n):
    """Generate raw customer demographics data with realistic imperfections"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'first_name': [random.choice([
            'John', 'Jane', 'Mike', 'Sarah', 'David', 'Emma', 'Chris', 
            'Lisa', 'Tom', 'Amy', 'Robert', 'Maria', None, ''  # Include missing values
        ]) for _ in range(n)],
        
        'last_name': [random.choice([
            'Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia',
            'Miller', 'Davis', 'Wilson', 'Taylor', None, ''
        ]) for _ in range(n)],
        
        'email': [f'user{i}@{"gmail.com" if random.random() > 0.3 else "yahoo.com"}' 
                  if random.random() > 0.05 else None for i in range(n)],
        
        'age': [random.choice([
            random.randint(18, 75), 
            None, 
            -5,      # Invalid age
            150,     # Invalid age
            random.randint(18, 75)
        ]) for _ in range(n)],
        
        'gender': [random.choice([
            'Male', 'Female', 'M', 'F', 'male', 'female', 
            'MALE', 'FEMALE', None, 'Other', 'Unknown'  # Inconsistent formats
        ]) for _ in range(n)],
        
        'location': [random.choice([
            'New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
            'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'Austin',
            'new york', 'NEW YORK', 'NY', None, ''  # Inconsistent formats
        ]) for _ in range(n)],
        
        'income_bracket': [random.choice([
            'Low', 'Medium', 'High', 'low', 'LOW', 
            'medium', 'MED', None, 'Unknown'
        ]) for _ in range(n)],
        
        'signup_date': [
            (datetime.now() - timedelta(days=random.randint(30, 1500))).strftime('%Y-%m-%d')
            if random.random() > 0.02 else None for _ in range(n)
        ],
        
        'phone': [
            f'+1-{random.randint(100,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}'
            if random.random() > 0.1 else None for _ in range(n)
        ]
    }
    
    df = pd.DataFrame(data)
    
    # Add some duplicate rows
    duplicates = df.sample(n=int(n * 0.02))
    df = pd.concat([df, duplicates], ignore_index=True)
    
    return df

# ======================
# RAW MARKETING ENGAGEMENT DATA
# ======================

def generate_raw_marketing_data(n):
    """Generate raw marketing engagement data"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'emails_sent_90d': np.random.randint(0, 50, n),
        'emails_opened_90d': [
            max(0, random.randint(-5, 40)) for _ in range(n)  # Some invalid negatives
        ],
        'emails_clicked_90d': np.random.randint(0, 20, n),
        'unsubscribed': [random.choice([0, 1, 'Yes', 'No', None, True, False]) for _ in range(n)],
        
        'campaigns_received': np.random.randint(0, 30, n),
        'campaigns_responded': np.random.randint(0, 15, n),
        
        'sms_sent': np.random.randint(0, 20, n),
        'sms_responded': np.random.randint(0, 10, n),
        
        'push_notifications_sent': np.random.randint(0, 100, n),
        'push_notifications_clicked': np.random.randint(0, 50, n),
        
        'last_email_open_date': [
            (datetime.now() - timedelta(days=random.randint(0, 180))).strftime('%Y-%m-%d')
            if random.random() > 0.15 else None for _ in range(n)
        ],
        
        'preferred_channel': [random.choice([
            'Email', 'SMS', 'Push', 'email', 'EMAIL', None, 'Unknown', 'social'
        ]) for _ in range(n)],
        
        'marketing_consent': [random.choice([
            1, 0, 'Yes', 'No', 'Y', 'N', None, True, False
        ]) for _ in range(n)]
    }
    
    return pd.DataFrame(data)

# ======================
# RAW PURCHASE DATA
# ======================

def generate_raw_purchase_data(n):
    """Generate raw purchase/transaction data"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'total_purchases': np.random.randint(0, 100, n),
        'total_spend': [round(random.uniform(-50, 5000), 2) for _ in range(n)],  # Some negatives
        
        'purchases_30d': np.random.randint(0, 15, n),
        'purchases_60d': np.random.randint(0, 25, n),
        'purchases_90d': np.random.randint(0, 40, n),
        
        'spend_30d': [round(random.uniform(0, 1000), 2) for _ in range(n)],
        'spend_60d': [round(random.uniform(0, 2000), 2) for _ in range(n)],
        'spend_90d': [round(random.uniform(0, 3000), 2) for _ in range(n)],
        
        'avg_order_value': [
            round(random.uniform(10, 500), 2) if random.random() > 0.1 else None 
            for _ in range(n)
        ],
        
        'last_purchase_date': [
            (datetime.now() - timedelta(days=random.randint(0, 365))).strftime('%Y-%m-%d')
            if random.random() > 0.1 else None for _ in range(n)
        ],
        
        'first_purchase_date': [
            (datetime.now() - timedelta(days=random.randint(100, 1000))).strftime('%Y-%m-%d')
            if random.random() > 0.05 else None for _ in range(n)
        ],
        
        'favorite_category': [random.choice([
            'Electronics', 'Clothing', 'Home', 'Sports', 'Beauty',
            'electronics', 'CLOTHING', None, 'Unknown', 'Other'
        ]) for _ in range(n)],
        
        'payment_method': [random.choice([
            'Credit Card', 'Debit Card', 'PayPal', 'Cash', 
            'credit card', 'CC', None, 'Unknown'
        ]) for _ in range(n)],
        
        'returns_count': np.random.randint(0, 20, n),
        'refund_amount': [round(random.uniform(0, 500), 2) for _ in range(n)]
    }
    
    return pd.DataFrame(data)

# ======================
# RAW WEBSITE BEHAVIOR DATA
# ======================

def generate_raw_website_data(n):
    """Generate raw website/app behavior data"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'website_visits_30d': np.random.randint(0, 50, n),
        'website_visits_60d': np.random.randint(0, 80, n),
        'website_visits_90d': np.random.randint(0, 120, n),
        
        'pages_viewed_30d': np.random.randint(0, 200, n),
        'avg_session_duration_mins': [
            round(random.uniform(0, 60), 2) if random.random() > 0.1 else None 
            for _ in range(n)
        ],
        
        'bounce_rate': [
            round(random.uniform(0, 100), 2) if random.random() > 0.08 else None 
            for _ in range(n)
        ],
        
        'app_sessions_30d': np.random.randint(0, 100, n),
        'app_sessions_60d': np.random.randint(0, 150, n),
        
        'last_login_date': [
            (datetime.now() - timedelta(days=random.randint(0, 200))).strftime('%Y-%m-%d')
            if random.random() > 0.1 else None for _ in range(n)
        ],
        
        'cart_abandonment_count': np.random.randint(0, 15, n),
        'wishlist_items': np.random.randint(0, 30, n),
        
        'device_type': [random.choice([
            'Mobile', 'Desktop', 'Tablet', 'mobile', 'DESKTOP', None
        ]) for _ in range(n)],
        
        'browser': [random.choice([
            'Chrome', 'Firefox', 'Safari', 'Edge', 'chrome', None, 'Unknown'
        ]) for _ in range(n)]
    }
    
    return pd.DataFrame(data)

# ======================
# RAW CUSTOMER SUPPORT DATA
# ======================

def generate_raw_support_data(n):
    """Generate raw customer support data"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'support_tickets_total': np.random.randint(0, 20, n),
        'support_tickets_90d': np.random.randint(0, 10, n),
        
        'complaints_total': np.random.randint(0, 10, n),
        'complaints_90d': np.random.randint(0, 5, n),
        
        'avg_resolution_time_hrs': [
            round(random.uniform(0, 72), 2) if random.random() > 0.1 else None 
            for _ in range(n)
        ],
        
        'satisfaction_score': [
            random.choice([1, 2, 3, 4, 5, None, 0, 6, -1])  # Some invalid values
            for _ in range(n)
        ],
        
        'nps_score': [
            random.choice(list(range(0, 11)) + [None, -1, 12])  # Some invalid
            for _ in range(n)
        ],
        
        'last_complaint_date': [
            (datetime.now() - timedelta(days=random.randint(0, 300))).strftime('%Y-%m-%d')
            if random.random() > 0.3 else None for _ in range(n)
        ],
        
        'escalations': np.random.randint(0, 5, n),
        
        'feedback_provided': [random.choice([
            0, 1, 'Yes', 'No', None, True, False
        ]) for _ in range(n)]
    }
    
    return pd.DataFrame(data)

# ======================
# RAW LOYALTY DATA
# ======================

def generate_raw_loyalty_data(n):
    """Generate raw loyalty program data"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'loyalty_member': [random.choice([
            0, 1, 'Yes', 'No', None, True, False, 'Y', 'N'
        ]) for _ in range(n)],
        
        'loyalty_tier': [random.choice([
            'Bronze', 'Silver', 'Gold', 'Platinum', 
            'bronze', 'GOLD', None, 'Unknown', 'None'
        ]) for _ in range(n)],
        
        'loyalty_points_balance': [
            random.randint(-100, 10000) if random.random() > 0.1 else None 
            for _ in range(n)
        ],
        
        'points_earned_90d': np.random.randint(0, 2000, n),
        'points_redeemed_90d': np.random.randint(0, 1500, n),
        
        'coupons_received': np.random.randint(0, 20, n),
        'coupons_used': np.random.randint(0, 15, n),
        
        'referrals_made': np.random.randint(0, 10, n),
        'referral_bonus_earned': [round(random.uniform(0, 200), 2) for _ in range(n)],
        
        'membership_start_date': [
            (datetime.now() - timedelta(days=random.randint(30, 1000))).strftime('%Y-%m-%d')
            if random.random() > 0.2 else None for _ in range(n)
        ],
        
        'rewards_redeemed_count': np.random.randint(0, 25, n)
    }
    
    return pd.DataFrame(data)

# ======================
# RAW CHURN LABELS
# ======================

def generate_raw_churn_labels(n):
    """Generate churn labels with some noise"""
    
    data = {
        'customer_id': [f'CUST_{str(i).zfill(6)}' for i in range(1, n + 1)],
        
        'churned': [random.choice([
            0, 0, 0, 1,  # ~25% churn rate
            'Yes', 'No', None, True, False
        ]) for _ in range(n)],
        
        'churn_date': [
            (datetime.now() - timedelta(days=random.randint(0, 90))).strftime('%Y-%m-%d')
            if random.random() > 0.75 else None for _ in range(n)
        ],
        
        'churn_reason': [random.choice([
            'Price', 'Competition', 'Service', 'Product Quality',
            'No Reason Given', None, 'Unknown', 'Other', 'price', 'COMPETITION'
        ]) for _ in range(n)]
    }
    
    return pd.DataFrame(data)


# ======================
# GENERATE AND SAVE RAW DATA
# ======================

print("Generating raw data...")

# Generate all raw datasets
raw_customers = generate_raw_customer_data(n_customers)
raw_marketing = generate_raw_marketing_data(n_customers)
raw_purchases = generate_raw_purchase_data(n_customers)
raw_website = generate_raw_website_data(n_customers)
raw_support = generate_raw_support_data(n_customers)
raw_loyalty = generate_raw_loyalty_data(n_customers)
raw_churn = generate_raw_churn_labels(n_customers)

# Save raw data
raw_customers.to_csv('data/raw/customers_raw.csv', index=False)
raw_marketing.to_csv('data/raw/marketing_engagement_raw.csv', index=False)
raw_purchases.to_csv('data/raw/purchases_raw.csv', index=False)
raw_website.to_csv('data/raw/website_behavior_raw.csv', index=False)
raw_support.to_csv('data/raw/customer_support_raw.csv', index=False)
raw_loyalty.to_csv('data/raw/loyalty_program_raw.csv', index=False)
raw_churn.to_csv('data/raw/churn_labels_raw.csv', index=False)

print("Raw data saved to 'data/raw/' directory")
print(f"Total customers: {len(raw_customers)}")