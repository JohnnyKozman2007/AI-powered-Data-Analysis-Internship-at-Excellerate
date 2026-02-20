import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import seaborn as sns
# Load the dataset with error handling for missing files
try:
    df = pd.read_csv('_Cleaned_Preprocessed_Dataset_Week1 - Sheet1.csv')
    print("Dataset loaded successfully")
    print(f"Initial dataset shape: {df.shape}")
except FileNotFoundError:
    raise FileNotFoundError("Could not find the file. Please check the file name and path.")

# ====================================================================
# DATA CLEANING PROCESS
# ====================================================================

print("\n=== DATA CLEANING PROCESS ===")

# Fix broken timestamps - handles 24:00 times and incomplete timestamps
def fix_broken_timestamps(value):
    if pd.isna(value):
        return np.nan
    
    value = str(value)
    
    # Convert 24:00 to next day at 00:00
    if '24:' in value:
        date_part = value.split(' ')[0]
        try:
            next_day = pd.to_datetime(date_part) + pd.Timedelta(days=1)
            return next_day.strftime('%m/%d/%Y 00:00:00')
        except:
            return np.nan
    
    # Add default time to timestamps missing time component
    if len(value) > 20 and ':' in value:
        parts = value.split(' ')
        if len(parts) >= 1:
            return f"{parts[0]} 12:00:00"
    
    return value

# Process all date columns to fix formatting issues
date_columns = ['Learner SignUp DateTime', 'Opportunity End Date', 'Date of Birth', 
                'Entry created at', 'Apply Date', 'Opportunity Start Date']

print("\nProcessing date columns...")
for col in date_columns:
    if col in df.columns:
        df[col] = df[col].apply(fix_broken_timestamps)
        df[col] = pd.to_datetime(df[col], errors='coerce', format='%m/%d/%Y %H:%M:%S')

# Clean text fields by standardizing formatting and handling null values
text_columns = ['First Name', 'Gender', 'Country', 'Institution Name', 
                'Current/Intended Major', 'Status Description']

print("\nCleaning text fields...")
for col in text_columns:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({'': np.nan, 'nan': np.nan, 'NaN': np.nan})
        df[col] = df[col].str.title()

# Standardize country names to consistent format (e.g., USA instead of United States)
country_mapping = {
    'United States': 'USA', 
    'US': 'USA', 
    'U.S.': 'USA',
    'United States Of America': 'USA',
    'United Kingdom': 'UK', 
    'U.K.': 'UK',
    'United Arab Emirates': 'UAE', 
    'U.A.E.': 'UAE'
}
df['Country'] = df['Country'].replace(country_mapping)
print("Standardized country names")

# Standardize gender values to consistent categories
gender_mapping = {
    'male': 'Male', 
    'female': 'Female', 
    'M': 'Male', 
    'F': 'Female',
    'Don\'t Want To Specify': 'Not Specified', 
    'Other': 'Not Specified',
    'Prefer Not To Say': 'Not Specified'
}
df['Gender'] = df['Gender'].replace(gender_mapping)
print("Standardized gender values")

print("\nHandling missing values...")
# Handle missing values with appropriate strategies for each column type
for col in ['Opportunity Start Date', 'Opportunity End Date']:
    if col in df.columns:
        df[col] = df[col].fillna(method='ffill').fillna(method='bfill')

df['Country'] = df['Country'].fillna('Unknown')
df['Gender'] = df['Gender'].fillna('Not Specified')
df['Status Description'] = df['Status Description'].fillna('Unknown')

if 'Status Code' in df.columns:
    median_status = df['Status Code'].median()
    df['Status Code'] = df['Status Code'].fillna(median_status)

# Remove duplicate records based on key identifier fields
duplicates_before = df.duplicated(subset=['Learner SignUp DateTime', 'First Name', 'Date of Birth']).sum()
df = df.drop_duplicates(subset=['Learner SignUp DateTime', 'First Name', 'Date of Birth'], keep='first')
duplicates_after = df.duplicated(subset=['Learner SignUp DateTime', 'First Name', 'Date of Birth']).sum()
print(f"Removed {duplicates_before - duplicates_after} duplicate records")

print("\nData cleaning completed")
print(f"Dataset shape after cleaning: {df.shape}")

# ====================================================================
# FEATURE ENGINEERING
# ====================================================================

print("\n=== FEATURE ENGINEERING ===")

print("\nCreating age-related features...")
# Create Age_Current: Calculate current age from date of birth
df['Age_Current'] = ((pd.Timestamp.now() - df['Date of Birth']).dt.days / 365.25).round(1)
df['Age_At_Signup'] = ((df['Learner SignUp DateTime'] - df['Date of Birth']).dt.days / 365.25).round(1)

def create_age_groups(age):
    if pd.isna(age):
        return 'Unknown'
    if age < 18:
        return 'Teen (Under 18)'
    elif age < 25:
        return 'Young Adult (18-24)'
    elif age < 35:
        return 'Early Career (25-34)'
    elif age < 50:
        return 'Mid Career (35-49)'
    else:
        return 'Experienced (50+)'
df['Age_Group'] = df['Age_Current'].apply(create_age_groups)
print(f"Age range: {df['Age_Current'].min():.1f} to {df['Age_Current'].max():.1f} years")
print(f"Average age: {df['Age_Current'].mean():.1f} years")

print("\nCreating engagement timing features...")
# Create Days_to_Apply: Time between signup and application
df['Days_to_Apply'] = (df['Apply Date'] - df['Learner SignUp DateTime']).dt.days

def categorize_application_speed(days):
    if pd.isna(days):
        return 'Unknown'
    if days < 0:
        return 'Applied Before Signup'
    elif days == 0:
        return 'Immediate (Same Day)'
    elif days <= 1:
        return 'Very Quick (Within 1 Day)'
    elif days <= 7:
        return 'Quick (Within Week)'
    elif days <= 30:
        return 'Moderate (Within Month)'
    else:
        return 'Slow (Over a Month)'
df['Application_Speed'] = df['Days_to_Apply'].apply(categorize_application_speed)
print(f"Average days to apply: {df['Days_to_Apply'].mean():.1f} days")

print("\nCreating opportunity duration feature...")
# Create Opportunity_Duration_Days: Length of opportunity in days
df['Opportunity_Duration_Days'] = (df['Opportunity End Date'] - df['Opportunity Start Date']).dt.days
print(f"Opportunity duration range: {df['Opportunity_Duration_Days'].min()} to {df['Opportunity_Duration_Days'].max()} days")

print("\nExtracting temporal features...")
# Extract temporal features from signup datetime for pattern analysis
df['Signup_Year'] = df['Learner SignUp DateTime'].dt.year
df['Signup_Month'] = df['Learner SignUp DateTime'].dt.month
df['Signup_Month_Name'] = df['Learner SignUp DateTime'].dt.month_name()
df['Signup_Day_of_Week'] = df['Learner SignUp DateTime'].dt.dayofweek
df['Signup_Day_Name'] = df['Learner SignUp DateTime'].dt.day_name()
df['Signup_Hour'] = df['Learner SignUp DateTime'].dt.hour

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'
df['Signup_Season'] = df['Signup_Month'].apply(get_season)

def get_time_of_day(hour):
    if 5 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 17:
        return 'Afternoon'
    elif 17 <= hour < 22:
        return 'Evening'
    else:
        return 'Night'
df['Time_of_Day'] = df['Signup_Hour'].apply(get_time_of_day)
print(f"Most common signup day: {df['Signup_Day_Name'].mode()[0]}")

print("\nCategorizing academic majors...")
# Create Major_Category: Group free-text majors into standardized categories
def categorize_major(major_text):
    major = str(major_text).lower()
    
    if any(word in major for word in ['computer', 'software', 'it', 'informatics', 'cyber']):
        return 'Computer Science & IT'
    elif any(word in major for word in ['data', 'ai', 'artificial', 'machine learning']):
        return 'Data Science & AI'
    elif any(word in major for word in ['business', 'management', 'administration', 'finance']):
        return 'Business & Management'
    elif any(word in major for word in ['engineer', 'mechanical', 'electrical', 'civil']):
        return 'Engineering'
    elif any(word in major for word in ['medical', 'medicine', 'health', 'nursing']):
        return 'Health & Medicine'
    elif any(word in major for word in ['science', 'biology', 'chemistry', 'physics']):
        return 'Natural Sciences'
    else:
        return 'Other Fields'
df['Major_Category'] = df['Current/Intended Major'].apply(categorize_major)
print(f"Top major category: {df['Major_Category'].mode()[0]}")

print("\nGrouping countries into regions...")
# Create Region: Group countries into geographic regions for regional analysis
def assign_region(country):
    country = str(country).lower()
    
    if country in ['usa', 'united states', 'us', 'america']:
        return 'North America'
    elif country in ['india', 'pakistan', 'bangladesh', 'nepal']:
        return 'South Asia'
    elif country in ['nigeria', 'ghana', 'kenya', 'ethiopia']:
        return 'Africa'
    elif country in ['uk', 'united kingdom', 'germany', 'france']:
        return 'Europe'
    elif country in ['china', 'japan', 'korea', 'singapore']:
        return 'East Asia'
    else:
        return 'Other Regions'
df['Region'] = df['Country'].apply(assign_region)
print(f"Most common region: {df['Region'].mode()[0]}")

print("\nCreating engagement score...")
# Create Engagement_Score: Composite score based on multiple engagement factors
df['Engagement_Score'] = 50

df['Speed_Score'] = df['Days_to_Apply'].apply(
    lambda x: 100 - min(100, x) if pd.notna(x) else 50
)

df['Age_Score'] = df['Age_Current'].apply(
    lambda x: max(0, 100 - abs(x - 30) * 3) if pd.notna(x) else 50
)

df['Time_Score'] = df['Signup_Hour'].apply(
    lambda x: 75 if 9 <= x <= 17 else 25 if 0 <= x <= 5 else 50
)

df['Engagement_Score'] = (df['Speed_Score'] + df['Age_Score'] + df['Time_Score']) / 3

def get_engagement_level(score):
    if pd.isna(score):
        return 'Unknown'
    if score >= 80:
        return 'Highly Engaged'
    elif score >= 60:
        return 'Moderately Engaged'
    elif score >= 40:
        return 'Average Engagement'
    else:
        return 'Low Engagement'
df['Engagement_Level'] = df['Engagement_Score'].apply(get_engagement_level)
print(f"Average engagement score: {df['Engagement_Score'].mean():.1f}/100")

print(f"\nFeature engineering complete - added {len([col for col in df.columns if any(x in col for x in ['Score', 'Group', 'Category', 'Region', 'Level'])])} new features")

















# # SCATTER PLOT: Application Speed vs Engagement Score
# plt.figure(figsize=(12, 8))

# # Create scatter plot with color coding by Application_Speed
# colors = {
#     'Applied Before Signup': 'purple',
#     'Immediate (Same Day)': 'green',
#     'Very Quick (Within 1 Day)': 'lime',
#     'Quick (Within Week)': 'yellow',
#     'Moderate (Within Month)': 'orange',
#     'Slow (Over a Month)': 'red'
# }

# # Plot each category separately
# for speed_category, color in colors.items():
#     subset = df[df['Application_Speed'] == speed_category]
#     plt.scatter(x=subset['Days_to_Apply'], 
#                 y=subset['Engagement_Score'],
#                 c=color,
#                 label=speed_category,
#                 alpha=0.6,
#                 s=60,  # Marker size
#                 edgecolors='black',
#                 linewidth=0.5)

# # Add labels and title
# plt.xlabel('Days to Apply (Negative = Applied Before Signup)', fontsize=12)
# plt.ylabel('Engagement Score', fontsize=12)
# plt.title('Scatter Plot: Application Speed vs Engagement Score\nEach point represents a learner', 
#           fontsize=14, fontweight='bold')

# # Add vertical line at Day 0
# plt.axvline(x=0, color='gray', linestyle='--', linewidth=1, alpha=0.7)

# # Add grid
# plt.grid(True, alpha=0.3)

# # Add legend
# plt.legend(title='Application Speed', bbox_to_anchor=(1.05, 1), loc='upper left')

# plt.tight_layout()
# plt.show()




















# SCATTER PLOT: Regional Engagement Analysis
plt.figure(figsize=(12, 8))

# Group by region and calculate statistics
region_stats = df.groupby('Region').agg({
    'Engagement_Score': 'mean',
    'First Name': 'count'
}).rename(columns={'First Name': 'Count'})

# Create scatter plot
plt.scatter(x=region_stats['Count'],
            y=region_stats['Engagement_Score'],
            s=region_stats['Count'] * 2,  # Bubble size based on participant count
            c=region_stats['Engagement_Score'],  # Color based on engagement score
            cmap='RdYlGn',  # Red-Yellow-Green colormap
            alpha=0.8,
            edgecolors='black',
            linewidth=1)

# Add region labels
for region in region_stats.index:
    plt.annotate(region,
                 xy=(region_stats.loc[region, 'Count'], region_stats.loc[region, 'Engagement_Score']),
                 xytext=(5, 5),
                 textcoords='offset points',
                 fontsize=9,
                 fontweight='bold',
                 alpha=0.8)

# Add labels and title
plt.xlabel('Number of Participants (Region Size)', fontsize=12)
plt.ylabel('Average Engagement Score', fontsize=12)
plt.title('Scatter Plot: Regional Engagement Analysis\n(Bubble size = participant count, Color = engagement score)', 
          fontsize=14, fontweight='bold')

# Add grid
plt.grid(True, alpha=0.3)

# Add colorbar
plt.colorbar(label='Engagement Score')

plt.tight_layout()
plt.show()



# Count completions per signup day
completions = df['Signup_Day_Name'].value_counts()

# Identify days below median
low_completion_days = completions[completions < completions.median()]

# Bar chart
completions.reindex(
    ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
).plot(kind='bar')
plt.title('Completions by Day')
plt.ylabel('Count')
plt.show()

print("Low completion days:", list(low_completion_days.index))












# import matplotlib.pyplot as plt
# import seaborn as sns

# # Boxplot for visual inspection
# sns.boxplot(y=df['Days_to_Apply'])
# plt.title('Completion Time Outliers')
# plt.show()

# # IQR outlier detection
# Q1 = df['Days_to_Apply'].quantile(0.25)
# Q3 = df['Days_to_Apply'].quantile(0.75)
# IQR = Q3 - Q1

# outliers = df[
#     (df['Days_to_Apply'] < Q1 - 1.5 * IQR) |
#     (df['Days_to_Apply'] > Q3 + 1.5 * IQR)
# ]

# print("Number of completion time outliers:", len(outliers))
# # Count completions per signup day
# completions = df['Signup_Day_Name'].value_counts()

# # Identify days below median
# low_completion_days = completions[completions < completions.median()]

# # Bar chart
# completions.reindex(
#     ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
# ).plot(kind='bar')
# plt.title('Completions by Day')
# plt.ylabel('Count')
# plt.show()

# print("Low completion days:", list(low_completion_days.index))










# ====================================================================
# DATA VALIDATION
# ====================================================================

print("\n=== DATA VALIDATION ===")

print("\nValidating age data...")
# Validate age values are within reasonable range
age_problems = df[(df['Age_Current'] < 0) | (df['Age_Current'] > 120)]
if len(age_problems) > 0:
    print(f"Found {len(age_problems)} problematic age values")
    median_age = df['Age_Current'].median()
    df.loc[(df['Age_Current'] < 0) | (df['Age_Current'] > 120), 'Age_Current'] = median_age
    print(f"Fixed by replacing with median age: {median_age:.1f}")
else:
    print("All age values are within reasonable range")

print("\nValidating date logic...")
# Validate date logic - fix negative opportunity durations
bad_durations = df[df['Opportunity_Duration_Days'] < 0]
if len(bad_durations) > 0:
    print(f"Found {len(bad_durations)} negative opportunity durations")
    mask = df['Opportunity_Duration_Days'] < 0
    df.loc[mask, ['Opportunity Start Date', 'Opportunity End Date']] = df.loc[mask, ['Opportunity End Date', 'Opportunity Start Date']].values
    print("Fixed by swapping start and end dates")
else:
    print("All opportunity durations are positive")

print("\nValidating new features...")
# Validate new feature ranges
score_min = df['Engagement_Score'].min()
score_max = df['Engagement_Score'].max()
if 0 <= score_min <= 100 and 0 <= score_max <= 100:
    print(f"Engagement scores valid: {score_min:.1f} to {score_max:.1f}")
else:
    print(f"Warning: Engagement scores outside expected range: {score_min:.1f} to {score_max:.1f}")

# Calculate overall data completeness
total_cells = df.shape[0] * df.shape[1]
missing_cells = df.isna().sum().sum()
completeness = ((total_cells - missing_cells) / total_cells) * 100
print(f"\nData completeness: {completeness:.1f}%")

# ====================================================================
# SAVE PROCESSED DATA
# ====================================================================

print("\n=== SAVING PROCESSED DATA ===")

output_filename = 'Cleaned_Preprocessed_Dataset_Week1.csv'
df.to_csv(output_filename, index=False)
print(f"Cleaned dataset saved to: {output_filename}")

summary_stats = {
    'Total Learners': len(df),
    'Total Features': len(df.columns),
    'Average Age': f"{df['Age_Current'].mean():.1f} years",
    'Most Common Region': df['Region'].mode()[0],
    'Most Common Major': df['Major_Category'].mode()[0],
    'Average Engagement Score': f"{df['Engagement_Score'].mean():.1f}/100",
    'Most Active Day': df['Signup_Day_Name'].mode()[0],
    'Data Quality Score': f"{completeness:.1f}% complete"
}

summary_df = pd.DataFrame(list(summary_stats.items()), columns=['Metric', 'Value'])
summary_filename = 'Dataset_Summary_Report.csv'
summary_df.to_csv(summary_filename, index=False)
print(f"Summary report saved to: {summary_filename}")

print("\n=== PROCESSING COMPLETE ===")
print(f"Final dataset shape: {df.shape}")
print(f"Total learners: {len(df)}")
print(f"Total features: {len(df.columns)}")





