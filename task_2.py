import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
try:
    df = pd.read_csv('_Cleaned_Preprocessed_Dataset_Week1 - Sheet1.csv')
    print("Dataset loaded successfully")
    print(f"Initial dataset shape: {df.shape}")
except FileNotFoundError:
    raise FileNotFoundError("Could not find the file. Please check the file name and path.")

# ====================================================================
# DATA CLEANING
# ====================================================================

print("\n=== DATA CLEANING ===")

# Fix timestamps
def fix_broken_timestamps(value):
    if pd.isna(value):
        return np.nan
    
    value = str(value)
    if '24:' in value:
        date_part = value.split(' ')[0]
        try:
            next_day = pd.to_datetime(date_part) + pd.Timedelta(days=1)
            return next_day.strftime('%m/%d/%Y 00:00:00')
        except:
            return np.nan
    return value

# Process date columns
date_columns = ['Learner SignUp DateTime', 'Opportunity End Date', 'Date of Birth', 
                'Entry created at', 'Apply Date', 'Opportunity Start Date']

for col in date_columns:
    if col in df.columns:
        df[col] = df[col].apply(fix_broken_timestamps)
        df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)

# Fill missing Date of Birth
if 'Date of Birth' in df.columns:
    dob_missing = df['Date of Birth'].isna().sum()
    if dob_missing > 0:
        df['Date of Birth'] = df['Date of Birth'].fillna(pd.Timestamp('1995-01-01'))

# Standardize text fields
text_columns = ['First Name', 'Gender', 'Country', 'Institution Name', 
                'Current/Intended Major', 'Status Description']

for col in text_columns:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

# Handle missing values
df['Country'] = df['Country'].fillna('Unknown')
df['Gender'] = df['Gender'].fillna('Not Specified')

# Remove duplicates
df = df.drop_duplicates(subset=['Learner SignUp DateTime', 'First Name', 'Date of Birth'], keep='first')
print(f"Dataset shape after cleaning: {df.shape}")

# ====================================================================
# FEATURE ENGINEERING FOR ANALYSIS
# ====================================================================

print("\n=== CREATING ANALYSIS FEATURES ===")

# Create completion time (Days_to_Apply)
df['Days_to_Apply'] = (df['Apply Date'] - df['Learner SignUp DateTime']).dt.days

# Create signup day features
df['Signup_Day_of_Week'] = df['Learner SignUp DateTime'].dt.dayofweek
df['Signup_Day_Name'] = df['Learner SignUp DateTime'].dt.day_name()

print(f"Average completion time: {df['Days_to_Apply'].mean():.1f} days")

# ====================================================================
# TASK 1: COMPLETION TIME OUTLIERS - MATHEMATICAL IDENTIFICATION
# ====================================================================

print("\n" + "="*60)
print("TASK 1: COMPLETION TIME OUTLIERS ANALYSIS")
print("="*60)

# Calculate statistics
completion_stats = df['Days_to_Apply'].describe()
print(f"\nCompletion Time Statistics:")
print(f"Count: {completion_stats['count']:.0f}")
print(f"Mean: {completion_stats['mean']:.1f} days")
print(f"Std Dev: {completion_stats['std']:.1f} days")
print(f"Min: {completion_stats['min']:.0f} days")
print(f"25th percentile (Q1): {completion_stats['25%']:.1f} days")
print(f"50th percentile (Median): {completion_stats['50%']:.1f} days")
print(f"75th percentile (Q3): {completion_stats['75%']:.1f} days")
print(f"Max: {completion_stats['max']:.0f} days")

# METHOD 1: IQR Outlier Detection (Standard Method)
Q1 = df['Days_to_Apply'].quantile(0.25)
Q3 = df['Days_to_Apply'].quantile(0.75)
IQR = Q3 - Q1
lower_bound_iqr = Q1 - 1.5 * IQR
upper_bound_iqr = Q3 + 1.5 * IQR

iqr_outliers = df[
    (df['Days_to_Apply'] < lower_bound_iqr) | 
    (df['Days_to_Apply'] > upper_bound_iqr)
]

print(f"\n--- IQR Method Outliers ---")
print(f"IQR: {IQR:.1f} days")
print(f"Lower bound (Q1 - 1.5*IQR): {lower_bound_iqr:.1f} days")
print(f"Upper bound (Q3 + 1.5*IQR): {upper_bound_iqr:.1f} days")
print(f"Number of outliers detected: {len(iqr_outliers)}")
print(f"Percentage of total: {(len(iqr_outliers)/len(df)*100):.1f}%")

# METHOD 2: Z-Score Outlier Detection (For normally distributed data)
mean_completion = df['Days_to_Apply'].mean()
std_completion = df['Days_to_Apply'].std()
z_scores = np.abs((df['Days_to_Apply'] - mean_completion) / std_completion)
zscore_outliers = df[z_scores > 3]  # More than 3 standard deviations

print(f"\n--- Z-Score Method Outliers ---")
print(f"Mean: {mean_completion:.1f} days")
print(f"Standard Deviation: {std_completion:.1f} days")
print(f"Number of outliers (>3 std dev): {len(zscore_outliers)}")
print(f"Percentage of total: {(len(zscore_outliers)/len(df)*100):.1f}%")

# METHOD 3: Percentile-based Outlier Detection
lower_percentile = df['Days_to_Apply'].quantile(0.01)  # Bottom 1%
upper_percentile = df['Days_to_Apply'].quantile(0.99)  # Top 1%
percentile_outliers = df[
    (df['Days_to_Apply'] < lower_percentile) | 
    (df['Days_to_Apply'] > upper_percentile)
]

print(f"\n--- Percentile Method Outliers ---")
print(f"1st percentile: {lower_percentile:.1f} days")
print(f"99th percentile: {upper_percentile:.1f} days")
print(f"Number of outliers (outside 1-99%): {len(percentile_outliers)}")
print(f"Percentage of total: {(len(percentile_outliers)/len(df)*100):.1f}%")

# Analyze characteristics of outliers
print(f"\n--- Characteristics of Outliers (IQR Method) ---")
if len(iqr_outliers) > 0:
    # Negative completion times (applied before signup)
    negative_outliers = iqr_outliers[iqr_outliers['Days_to_Apply'] < 0]
    print(f"Negative completion times (applied before signup): {len(negative_outliers)}")
    if len(negative_outliers) > 0:
        print(f"  Range: {negative_outliers['Days_to_Apply'].min()} to {negative_outliers['Days_to_Apply'].max()} days")
        print(f"  Average: {negative_outliers['Days_to_Apply'].mean():.1f} days")
    
    # Extremely long completion times
    long_outliers = iqr_outliers[iqr_outliers['Days_to_Apply'] > upper_bound_iqr]
    print(f"Extremely long completion times: {len(long_outliers)}")
    if len(long_outliers) > 0:
        print(f"  Range: {long_outliers['Days_to_Apply'].min()} to {long_outliers['Days_to_Apply'].max()} days")
        print(f"  Average: {long_outliers['Days_to_Apply'].mean():.1f} days")
    
    # Zero or same-day completion
    same_day = iqr_outliers[iqr_outliers['Days_to_Apply'] == 0]
    print(f"Same-day completions (outliers): {len(same_day)}")
    
    # Regional distribution of outliers
    if 'Country' in df.columns:
        outlier_countries = iqr_outliers['Country'].value_counts().head(5)
        print(f"\nTop 5 countries with outliers:")
        for country, count in outlier_countries.items():
            print(f"  {country}: {count} outliers")

# Investigate possible causes for outliers
print(f"\n--- Possible Causes Investigation ---")
print("1. Data Entry Errors:")
print("   - Negative values may indicate timestamp errors")
print("   - Extremely large values (>1000 days) may be placeholder dates")
print("\n2. System Issues:")
print("   - Clock synchronization problems between systems")
print("   - Timezone conversion errors")
print("\n3. Business Process Anomalies:")
print("   - Applications processed before official signup")
print("   - Batch processing delays")
print("   - Manual entry corrections")

# Recommendations for handling outliers
print(f"\n--- Recommendations ---")
print("1. For analysis purposes:")
print("   - Consider capping outliers at reasonable bounds (e.g., 0-365 days)")
print("   - Use median instead of mean for central tendency")
print("\n2. For data quality:")
print("   - Investigate negative completion times as potential data errors")
print("   - Flag values > 1 year for manual review")
print("\n3. For business insights:")
print("   - Segment analysis: analyze outliers separately from normal cases")
print("   - Investigate if outliers represent specific user segments or processes")

# ====================================================================
# TASK 2: LOW COMPLETION DAYS ANALYSIS
# ====================================================================

print("\n" + "="*60)
print("TASK 2: LOW COMPLETION DAYS ANALYSIS")
print("="*60)

# Count completions by day of week
completions_by_day = df['Signup_Day_Name'].value_counts().reindex(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
)

print(f"\nCompletions by Day of Week:")
total_completions = completions_by_day.sum()
for day, count in completions_by_day.items():
    percentage = (count / total_completions) * 100
    print(f"{day}: {count} completions ({percentage:.1f}%)")

# Calculate statistics
mean_completions = completions_by_day.mean()
median_completions = completions_by_day.median()
std_completions = completions_by_day.std()

print(f"\nDaily Completion Statistics:")
print(f"Mean completions per day: {mean_completions:.1f}")
print(f"Median completions per day: {median_completions:.1f}")
print(f"Standard deviation: {std_completions:.1f}")

# Identify low completion days
print(f"\n--- Identifying Low Completion Days ---")

# METHOD 1: Below mean
low_days_mean = completions_by_day[completions_by_day < mean_completions]
print(f"\n1. Days below mean ({mean_completions:.1f}):")
for day in low_days_mean.index:
    print(f"   {day}: {low_days_mean[day]} completions")

# METHOD 2: Below median
low_days_median = completions_by_day[completions_by_day < median_completions]
print(f"\n2. Days below median ({median_completions:.1f}):")
for day in low_days_median.index:
    print(f"   {day}: {low_days_median[day]} completions")

# METHOD 3: Statistical significance (more than 1 standard deviation below mean)
significantly_low = completions_by_day[completions_by_day < (mean_completions - std_completions)]
print(f"\n3. Significantly low days (>1 std dev below mean):")
if len(significantly_low) > 0:
    for day in significantly_low.index:
        deviation = (significantly_low[day] - mean_completions) / std_completions
        print(f"   {day}: {significantly_low[day]} completions ({deviation:.1f} std dev below mean)")
else:
    print("   No days are more than 1 standard deviation below the mean")

# METHOD 4: Bottom quartile
bottom_quartile = completions_by_day.quantile(0.25)
low_days_quartile = completions_by_day[completions_by_day <= bottom_quartile]
print(f"\n4. Days in bottom quartile (≤{bottom_quartile:.1f} completions):")
for day in low_days_quartile.index:
    print(f"   {day}: {low_days_quartile[day]} completions")

# Weekend vs Weekday analysis
weekend_days = ['Saturday', 'Sunday']
weekday_days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']

weekend_completions = completions_by_day[weekend_days].sum()
weekday_completions = completions_by_day[weekday_days].sum()

print(f"\n--- Weekend vs Weekday Analysis ---")
print(f"Weekday completions (Mon-Fri): {weekday_completions} ({weekday_completions/total_completions*100:.1f}%)")
print(f"Weekend completions (Sat-Sun): {weekend_completions} ({weekend_completions/total_completions*100:.1f}%)")
print(f"Weekday average: {weekday_completions/5:.1f} per day")
print(f"Weekend average: {weekend_completions/2:.1f} per day")

# Investigate possible causes
print(f"\n--- Possible Causes for Low Completion Days ---")
print("\n1. BUSINESS HOURS EFFECT:")
print("   - Weekends typically have reduced business hours")
print("   - Limited customer support availability")
print("   - No business development activities")
print("\n2. USER BEHAVIOR PATTERNS:")
print("   - Users less likely to complete formal processes on weekends")
print("   - Preference for weekdays for official/educational activities")
print("   - Distractions and competing priorities on weekends")
print("\n3. SYSTEM/SERVICE AVAILABILITY:")
print("   - Possible system maintenance on weekends")
print("   - Reduced promotional activities")
print("   - Limited marketing campaigns")
print("\n4. CULTURAL FACTORS:")
print("   - Weekend as family/leisure time in many cultures")
print("   - Religious observances affecting certain days")
print("   - Regional holidays not accounted for in analysis")

# Recommendations for improving low completion days
print(f"\n--- Recommendations for Improvement ---")
print("\n1. PROMOTIONAL STRATEGIES:")
print("   - Target weekend-specific promotions")
print("   - Create weekend-exclusive offers")
print("   - Increase digital marketing on low-performing days")
print("\n2. SERVICE OPTIMIZATION:")
print("   - Extend customer support hours on weekends")
print("   - Implement chatbot/automated assistance for weekends")
print("   - Schedule system maintenance on lowest-traffic days")
print("\n3. USER ENGAGEMENT:")
print("   - Send reminder emails on Thursday/Friday for weekend completion")
print("   - Create mobile-friendly processes for weekend access")
print("   - Implement gamification for weekend completions")
print("\n4. MONITORING & ANALYSIS:")
print("   - Track completion patterns by time of day")
print("   - Analyze geographic variations in day preferences")
print("   - Conduct user surveys to understand barriers")

# Save detailed analysis to file
print(f"\n=== SAVING ANALYSIS RESULTS ===")

# Create outlier analysis dataframe
outlier_analysis = pd.DataFrame({
    'Outlier_Detection_Method': ['IQR', 'Z-Score', 'Percentile'],
    'Number_of_Outliers': [len(iqr_outliers), len(zscore_outliers), len(percentile_outliers)],
    'Percentage_of_Total': [
        len(iqr_outliers)/len(df)*100,
        len(zscore_outliers)/len(df)*100,
        len(percentile_outliers)/len(df)*100
    ],
    'Lower_Bound': [lower_bound_iqr, mean_completion - 3*std_completion, lower_percentile],
    'Upper_Bound': [upper_bound_iqr, mean_completion + 3*std_completion, upper_percentile]
})

# Create day analysis dataframe
day_analysis = pd.DataFrame({
    'Day': completions_by_day.index,
    'Completions': completions_by_day.values,
    'Percentage': (completions_by_day.values / total_completions * 100),
    'Below_Mean': completions_by_day.values < mean_completions,
    'Below_Median': completions_by_day.values < median_completions,
    'Std_Dev_From_Mean': (completions_by_day.values - mean_completions) / std_completions
})

# Save to CSV
outlier_analysis.to_csv('Completion_Time_Outliers_Analysis.csv', index=False)
day_analysis.to_csv('Low_Completion_Days_Analysis.csv', index=False)

print(f"Outlier analysis saved to: Completion_Time_Outliers_Analysis.csv")
print(f"Day analysis saved to: Low_Completion_Days_Analysis.csv")

print(f"\n=== ANALYSIS COMPLETE ===")
print(f"Total records analyzed: {len(df)}")
print(f"Average completion time: {df['Days_to_Apply'].mean():.1f} days")
print(f"Most active day: {completions_by_day.idxmax()} ({completions_by_day.max()} completions)")
print(f"Least active day: {completions_by_day.idxmin()} ({completions_by_day.min()} completions)")