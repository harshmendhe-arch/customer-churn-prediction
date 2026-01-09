# generate_processed_data.py

import pandas as pd
import numpy as np
from datetime import datetime
import os

os.makedirs('data/processed', exist_ok=True)

# ======================
# DATA CLEANING FUNCTIONS
# ======================

def clean_customer_data(df):
    """Clean customer demographics data"""
    
    df = df.drop_duplicates(subset=['customer_id'], keep='first')
    
    # Clean names
    df['first_name'] = df['first_name'].replace('', np.nan)
    df['first_name'] = df['first_name'].fillna('Unknown')
    df['last_name'] = df['last_name'].replace('', np.nan)
    df['last_name'] = df['last_name'].fillna('Unknown')
    
    # Clean age - keep valid ages only
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['age'] = df['age'].apply(lambda x: x if pd.isna(x) or (18 <= x <= 100) else np.nan)
    df['age'] = df['age'].fillna(df['age'].median())
    df['age'] = df['age'].astype(int)
    
    # Standardize gender
    gender_map = {
        'male': 'Male', 'm': 'Male', 'MALE': 'Male',
        'female': 'Female', 'f': 'Female', 'FEMALE': 'Female',
        'other': 'Other', 'unknown': 'Unknown'
    }
    df['gender'] = df['gender'].str.lower().map(gender_map).fillna('Unknown')
    
    # Standardize location
    df['location'] = df['location'].replace('', np.nan)
    df['location'] = df['location'].str.title()
    df['location'] = df['location'].replace({'Ny': 'New York'})
    df['location'] = df['location'].fillna('Unknown')
    
    # Standardize income bracket
    income_map = {
        'low': 'Low', 'medium': 'Medium', 'med': 'Medium', 'high': 'High'
    }
    df['income_bracket'] = df['income_bracket'].str.lower().map(income_map).fillna('Unknown')
    
    # Clean dates
    df['signup_date'] = pd.to_datetime(df['signup_date'], errors='coerce')
    df['signup_date'] = df['signup_date'].fillna(df['signup_date'].mode()[0])
    
    # Calculate tenure
    df['tenure_days'] = (datetime.now() - df['signup_date']).dt.days
    
    # Create age groups
    df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 100],
                             labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+'])
    
    return df

def clean_marketing_data(df):
    """Clean marketing engagement data"""
    
    # Fix negative values
    df['emails_opened_90d'] = df['emails_opened_90d'].apply(lambda x: max(0, x))
    
    # Standardize boolean columns
    bool_map = {'yes': 1, 'no': 0, 'true': 1, 'false': 0, '1': 1, '0': 0}
    df['unsubscribed'] = df['unsubscribed'].astype(str).str.lower().map(bool_map).fillna(0).astype(int)
    df['marketing_consent'] = df['marketing_consent'].astype(str).str.lower().map(bool_map).fillna(1).astype(int)
    
    # Standardize preferred channel
    channel_map = {
        'email': 'Email', 'sms': 'SMS', 'push': 'Push', 'social': 'Social'
    }
    df['preferred_channel'] = df['preferred_channel'].str.lower().map(channel_map).fillna('Email')
    
    # Calculate engagement metrics
    df['email_open_rate'] = np.where(
        df['emails_sent_90d'] > 0,
        round(df['emails_opened_90d'] / df['emails_sent_90d'] * 100, 2),
        0
    )
    
    df['email_click_rate'] = np.where(
        df['emails_opened_90d'] > 0,
        round(df['emails_clicked_90d'] / df['emails_opened_90d'] * 100, 2),
        0
    )
    
    df['campaign_response_rate'] = np.where(
        df['campaigns_received'] > 0,
        round(df['campaigns_responded'] / df['campaigns_received'] * 100, 2),
        0
    )
    
    # Clean dates
    df['last_email_open_date'] = pd.to_datetime(df['last_email_open_date'], errors='coerce')
    df['days_since_email_open'] = (datetime.now() - df['last_email_open_date']).dt.days
    df['days_since_email_open'] = df['days_since_email_open'].fillna(999)
    
    return df

def clean_purchase_data(df):
    """Clean purchase/transaction data"""
    
    # Fix negative values
    df['total_spend'] = df['total_spend'].apply(lambda x: max(0, x))
    
    # Fill missing values
    df['avg_order_value'] = df['avg_order_value'].fillna(df['avg_order_value'].median())
    
    # Standardize category
    df['favorite_category'] = df['favorite_category'].str.title()
    df['favorite_category'] = df['favorite_category'].fillna('Unknown')
    
    # Standardize payment method
    payment_map = {
        'Credit Card': 'Credit Card', 'credit card': 'Credit Card', 'cc': 'Credit Card',
        'Debit Card': 'Debit Card', 'debit card': 'Debit Card',
        'PayPal': 'PayPal', 'paypal': 'PayPal',
        'Cash': 'Cash', 'cash': 'Cash'
    }
    df['payment_method'] = df['payment_method'].map(payment_map).fillna('Unknown')
    
    # Clean dates
    df['last_purchase_date'] = pd.to_datetime(df['last_purchase_date'], errors='coerce')
    df['first_purchase_date'] = pd.to_datetime(df['first_purchase_date'], errors='coerce')
    
    # Calculate RFM metrics
    df['recency_days'] = (datetime.now() - df['last_purchase_date']).dt.days
    df['recency_days'] = df['recency_days'].fillna(999)
    
    df['frequency'] = df['total_purchases']
    df['monetary'] = df['total_spend']
    
    # RFM Scores (1-5 scale)
    df['recency_score'] = pd.qcut(df['recency_days'], q=5, labels=[5, 4, 3, 2, 1], duplicates='drop')
    df['frequency_score'] = pd.qcut(df['frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
    df['monetary_score'] = pd.qcut(df['monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5], duplicates='drop')
    
    # Calculate return rate
    df['return_rate'] = np.where(
        df['total_purchases'] > 0,
        round(df['returns_count'] / df['total_purchases'] * 100, 2),
        0
    )
    
    return df

def clean_website_data(df):
    """Clean website behavior data"""
    
    # Fill missing values
    df['avg_session_duration_mins'] = df['avg_session_duration_mins'].fillna(
        df['avg_session_duration_mins'].median()
    )
    df['bounce_rate'] = df['bounce_rate'].fillna(df['bounce_rate'].median())
    
    # Standardize device type
    df['device_type'] = df['device_type'].str.title()
    df['device_type'] = df['device_type'].fillna('Unknown')
    
    # Standardize browser
    df['browser'] = df['browser'].str.title()
    df['browser'] = df['browser'].fillna('Unknown')
    
    # Clean dates
    df['last_login_date'] = pd.to_datetime(df['last_login_date'], errors='coerce')
    df['days_since_login'] = (datetime.now() - df['last_login_date']).dt.days
    df['days_since_login'] = df['days_since_login'].fillna(999)
    
    # Calculate engagement score
    df['web_engagement_score'] = (
        df['website_visits_30d'] * 0.3 +
        df['pages_viewed_30d'] * 0.1 +
        df['avg_session_duration_mins'] * 0.3 +
        (100 - df['bounce_rate']) * 0.3
    ).round(2)
    
    # Calculate cart abandonment rate
    df['cart_abandonment_rate'] = np.where(
        (df['cart_abandonment_count'] + df['website_visits_30d']) > 0,
        round(df['cart_abandonment_count'] / (df['cart_abandonment_count'] + df['website_visits_30d']) * 100, 2),
        0
    )
    
    return df

def clean_support_data(df):
    """Clean customer support data"""
    
    # Fill missing values
    df['avg_resolution_time_hrs'] = df['avg_resolution_time_hrs'].fillna(
        df['avg_resolution_time_hrs'].median()
    )
    
    # Fix invalid satisfaction scores
    df['satisfaction_score'] = df['satisfaction_score'].apply(
        lambda x: x if pd.notna(x) and 1 <= x <= 5 else np.nan
    )
    df['satisfaction_score'] = df['satisfaction_score'].fillna(3)
    
    # Fix invalid NPS scores
    df['nps_score'] = df['nps_score'].apply(
        lambda x: x if pd.notna(x) and 0 <= x <= 10 else np.nan
    )
    df['nps_score'] = df['nps_score'].fillna(df['nps_score'].median())
    
    # Standardize boolean
    bool_map = {'yes': 1, 'no': 0, 'true': 1, 'false': 0, '1': 1, '0': 0}
    df['feedback_provided'] = df['feedback_provided'].astype(str).str.lower().map(bool_map).fillna(0).astype(int)
    
    # Create NPS categories
    df['nps_category'] = pd.cut(df['nps_score'], 
                                 bins=[-1, 6, 8, 10], 
                                 labels=['Detractor', 'Passive', 'Promoter'])
    
    # Calculate support intensity
    df['support_intensity'] = df['support_tickets_90d'] + df['complaints_90d'] * 2
    
    return df

def clean_loyalty_data(df):
    """Clean loyalty program data"""
    
    # Standardize boolean
    bool_map = {'yes': 1, 'no': 0, 'true': 1, 'false': 0, '1': 1, '0': 0, 'y': 1, 'n': 0}
    df['loyalty_member'] = df['loyalty_member'].astype(str).str.lower().map(bool_map).fillna(0).astype(int)
    
    # Standardize tier
    tier_map = {
        'bronze': 'Bronze', 'silver': 'Silver', 'gold': 'Gold', 'platinum': 'Platinum'
    }
    df['loyalty_tier'] = df['loyalty_tier'].str.lower().map(tier_map).fillna('None')
    
    # Fix negative points
    df['loyalty_points_balance'] = df['loyalty_points_balance'].apply(lambda x: max(0, x) if pd.notna(x) else 0)
    
    # Calculate coupon usage rate
    df['coupon_usage_rate'] = np.where(
        df['coupons_received'] > 0,
        round(df['coupons_used'] / df['coupons_received'] * 100, 2),
        0
    )
    
    # Calculate points velocity
    df['points_velocity'] = df['points_earned_90d'] - df['points_redeemed_90d']
    
    return df

def clean_churn_labels(df):
    """Clean churn labels"""
    
    # Standardize boolean
    bool_map = {'yes': 1, 'no': 0, 'true': 1, 'false': 0, '1': 1, '0': 0}
    df['churned'] = df['churned'].astype(str).str.lower().map(bool_map).fillna(0).astype(int)
    
    # Standardize churn reason
    df['churn_reason'] = df['churn_reason'].str.title()
    df['churn_reason'] = df['churn_reason'].fillna('Not Churned')
    
    return df


# ======================
# LOAD, CLEAN, AND SAVE
# ======================

print("Loading raw data...")
raw_customers = pd.read_csv('data/raw/customers_raw.csv')
raw_marketing = pd.read_csv('data/raw/marketing_engagement_raw.csv')
raw_purchases = pd.read_csv('data/raw/purchases_raw.csv')
raw_website = pd.read_csv('data/raw/website_behavior_raw.csv')
raw_support = pd.read_csv('data/raw/customer_support_raw.csv')
raw_loyalty = pd.read_csv('data/raw/loyalty_program_raw.csv')
raw_churn = pd.read_csv('data/raw/churn_labels_raw.csv')

print("Cleaning data...")
clean_customers = clean_customer_data(raw_customers)
clean_marketing = clean_marketing_data(raw_marketing)
clean_purchases = clean_purchase_data(raw_purchases)
clean_website = clean_website_data(raw_website)
clean_support = clean_support_data(raw_support)
clean_loyalty = clean_loyalty_data(raw_loyalty)
clean_churn = clean_churn_labels(raw_churn)

# Save cleaned individual datasets
clean_customers.to_csv('data/processed/customers_cleaned.csv', index=False)
clean_marketing.to_csv('data/processed/marketing_cleaned.csv', index=False)
clean_purchases.to_csv('data/processed/purchases_cleaned.csv', index=False)
clean_website.to_csv('data/processed/website_cleaned.csv', index=False)
clean_support.to_csv('data/processed/support_cleaned.csv', index=False)
clean_loyalty.to_csv('data/processed/loyalty_cleaned.csv', index=False)
clean_churn.to_csv('data/processed/churn_cleaned.csv', index=False)

# ======================
# CREATE MASTER DATASET
# ======================

print("Creating master dataset...")

# Merge all datasets
master_df = clean_customers.merge(clean_marketing, on='customer_id', how='left')
master_df = master_df.merge(clean_purchases, on='customer_id', how='left')
master_df = master_df.merge(clean_website, on='customer_id', how='left')
master_df = master_df.merge(clean_support, on='customer_id', how='left')
master_df = master_df.merge(clean_loyalty, on='customer_id', how='left')
master_df = master_df.merge(clean_churn[['customer_id', 'churned', 'churn_reason']], on='customer_id', how='left')

# Save master dataset
master_df.to_csv('data/processed/master_dataset.csv', index=False)

print("Processed data saved to 'data/processed/' directory")
print(f"Master dataset shape: {master_df.shape}")