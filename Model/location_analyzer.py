import pandas as pd
import re
from collections import Counter

def analyze_location_data(users_file):
    """
    Analyze the location data in the users.csv file to understand how
    specific and granular the location information is.
    
    Parameters:
    -----------
    users_file : str
        Path to the users.csv file
    """
    # Load the users data
    print(f"Loading user data from {users_file}...")
    users_df = pd.read_csv(users_file)
    total_users = len(users_df)
    
    # Check for null values
    null_locations = users_df['location'].isna().sum()
    valid_locations = total_users - null_locations
    
    print(f"\nLocation Data Completeness:")
    print(f"  Total users: {total_users}")
    print(f"  Users with location data: {valid_locations} ({valid_locations/total_users:.1%})")
    print(f"  Users without location data: {null_locations} ({null_locations/total_users:.1%})")
    
    # Filter to only users with location data
    users_with_loc = users_df[users_df['location'].notna()]
    
    # Sample some location entries
    print("\nSample Location Entries:")
    for loc in users_with_loc['location'].sample(min(10, valid_locations)).tolist():
        print(f"  {loc}")
    
    # Analyze location format
    print("\nLocation Format Analysis:")
    
    # Count locations with city and state/country format (City, State)
    city_state_pattern = re.compile(r"^[^,]+,\s*[^,]+$")
    has_city_state = users_with_loc['location'].str.contains(city_state_pattern, regex=True, na=False).sum()
    
    # Count locations with just a city name (no comma)
    city_only_pattern = re.compile(r"^[^,]+$")
    has_city_only = users_with_loc['location'].str.contains(city_only_pattern, regex=True, na=False).sum() - has_city_state
    
    # Count locations with more detailed info (more than one comma)
    detailed_pattern = re.compile(r"^.*,.*,.*$")
    has_detailed = users_with_loc['location'].str.contains(detailed_pattern, regex=True, na=False).sum()
    
    print(f"  City, State/Country format: {has_city_state} ({has_city_state/valid_locations:.1%})")
    print(f"  City only format: {has_city_only} ({has_city_only/valid_locations:.1%})")
    print(f"  More detailed format: {has_detailed} ({has_detailed/valid_locations:.1%})")
    
    # Extract city names (assuming first part before comma is city)
    def extract_city(location_str):
        if pd.isna(location_str):
            return None
        return location_str.split(',')[0].strip()
    
    users_with_loc['city'] = users_with_loc['location'].apply(extract_city)
    
    # Count top cities
    city_counts = Counter(users_with_loc['city'].dropna())
    top_cities = city_counts.most_common(10)
    
    print("\nTop 10 Cities:")
    for city, count in top_cities:
        print(f"  {city}: {count} users ({count/valid_locations:.1%})")
    
    # Check for various location types
    print("\nLocation Specificity Analysis:")
    
    # See if any locations have postal codes
    has_postal_code = users_with_loc['location'].str.contains(r'\d{5}', regex=True, na=False).sum()
    print(f"  Locations with postal codes: {has_postal_code} ({has_postal_code/valid_locations:.1%})")
    
    # Count countries mentioned
    def extract_country(location_str):
        if pd.isna(location_str):
            return None
        parts = location_str.split(',')
        if len(parts) >= 2:
            return parts[-1].strip()
        return None
    
    users_with_loc['country'] = users_with_loc['location'].apply(extract_country)
    country_counts = Counter(users_with_loc['country'].dropna())
    top_countries = country_counts.most_common(5)
    
    print("\nTop 5 Countries/Regions (from last part of location string):")
    for country, count in top_countries:
        print(f"  {country}: {count} users ({count/valid_locations:.1%})")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    users_file = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/users.csv"
    analyze_location_data(users_file)
