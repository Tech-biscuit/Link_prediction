import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees).
    Uses the Haversine formula.
    
    Parameters:
    -----------
    lat1, lon1 : float
        Latitude and longitude of the first point (in degrees)
    lat2, lon2 : float
        Latitude and longitude of the second point (in degrees)
        
    Returns:
    --------
    float
        Distance between the points in kilometers
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in kilometers
    r = 6371
    
    # Return distance in kilometers
    return c * r

def compute_proximity_score(lat1, lon1, lat2, lon2, gamma=0.05):
    """
    Compute a proximity score between two locations using an exponential decay function.
    The score is 1 when the distance is 0, and approaches 0 as the distance increases.
    
    Parameters:
    -----------
    lat1, lon1 : float
        Latitude and longitude of the first point (in degrees)
    lat2, lon2 : float
        Latitude and longitude of the second point (in degrees)
    gamma : float, optional
        Decay rate parameter. Higher values make the score decay faster with distance.
        Default is 0.05, which means a 20 km distance gives a score of ~0.37.
        
    Returns:
    --------
    float
        Proximity score between 0 and 1
    """
    # Handle missing coordinates
    if None in (lat1, lon1, lat2, lon2) or np.nan in (lat1, lon1, lat2, lon2):
        return 0.0
    
    # Calculate distance
    distance = haversine_distance(lat1, lon1, lat2, lon2)
    
    # Convert to proximity score using exponential decay
    proximity_score = np.exp(-gamma * distance)
    
    return proximity_score

def compute_event_proximity_scores(user_id, candidate_events, members_df=None, user_location=None):
    """
    Compute proximity scores for a set of candidate events for a given user.
    
    Parameters:
    -----------
    user_id : int
        ID of the user
    candidate_events : pandas.DataFrame
        DataFrame containing candidate events, must include event location (lat/lon) columns
    members_df : pandas.DataFrame, optional
        DataFrame containing user information, including location
    user_location : tuple, optional
        (latitude, longitude) of the user. If provided, this overrides looking up 
        from members_df
        
    Returns:
    --------
    dict
        Dictionary mapping event IDs to proximity scores
    """
    # Get user location
    user_lat, user_lon = None, None
    
    if user_location is not None:
        user_lat, user_lon = user_location
    elif members_df is not None:
        # Find the user in the members_df
        user_row = members_df[members_df['member_id'] == user_id]
        if not user_row.empty:
            user_lat = user_row['lat'].iloc[0]
            user_lon = user_row['lon'].iloc[0]
    
    # If user location is not available, return zero proximity for all events
    if user_lat is None or user_lon is None or pd.isna(user_lat) or pd.isna(user_lon):
        print(f"Warning: Location data not available for user {user_id}")
        return {event_id: 0.0 for event_id in candidate_events['event_id'].astype(str)}
    
    # Initialize the results dictionary
    proximity_scores = {}
    
    # Check if event location data is directly available in candidate_events
    event_has_location = 'lat' in candidate_events.columns and 'lon' in candidate_events.columns
    
    if not event_has_location:
        # If events don't have direct lat/lon, see if we can get location from group_id
        if 'group_id' in candidate_events.columns:
            # Try to load groups data (assumes it has location info)
            try:
                # This would need to be adjusted to your actual file path
                groups_df = pd.read_csv('/Dataset/Nashville Meetup/meta_groups.csv')
                if 'lat' in groups_df.columns and 'lon' in groups_df.columns:
                    # Merge in the group location data
                    candidate_events = pd.merge(
                        candidate_events,
                        groups_df[['group_id', 'lat', 'lon']],
                        on='group_id',
                        how='left'
                    )
                    event_has_location = True
            except Exception as e:
                print(f"Could not load group location data: {e}")
    
    # Compute proximity score for each event
    for _, event in candidate_events.iterrows():
        event_id = str(event['event_id'])
        
        if event_has_location and pd.notna(event['lat']) and pd.notna(event['lon']):
            # Calculate proximity score
            proximity_scores[event_id] = compute_proximity_score(
                user_lat, user_lon, 
                event['lat'], event['lon']
            )
        else:
            # If event has no location, assign a default score
            proximity_scores[event_id] = 0.0
    
    return proximity_scores

def test_distance_functions():
    """
    Test the distance calculation functions with known locations.
    
    Returns:
    --------
    None, prints test results
    """
    print("Testing distance calculation functions...")
    
    # Test 1: Same location should have 0 distance and proximity score 1
    lat1, lon1 = 36.1622, -86.7744  # Nashville, TN
    dist = haversine_distance(lat1, lon1, lat1, lon1)
    prox = compute_proximity_score(lat1, lon1, lat1, lon1)
    print(f"Test 1 - Same location (Nashville to Nashville):")
    print(f"  Distance: {dist:.2f} km (expected: 0 km)")
    print(f"  Proximity: {prox:.6f} (expected: 1.0)")
    
    # Test 2: Nashville to Memphis (~315 km)
    lat2, lon2 = 35.1495, -90.0490  # Memphis, TN
    dist = haversine_distance(lat1, lon1, lat2, lon2)
    prox = compute_proximity_score(lat1, lon1, lat2, lon2)
    print(f"Test 2 - Medium distance (Nashville to Memphis):")
    print(f"  Distance: {dist:.2f} km (expected: ~315 km)")
    print(f"  Proximity: {prox:.6f}")
    
    # Test 3: Nashville to London (large distance)
    lat3, lon3 = 51.5074, -0.1278  # London, UK
    dist = haversine_distance(lat1, lon1, lat3, lon3)
    prox = compute_proximity_score(lat1, lon1, lat3, lon3)
    print(f"Test 3 - Large distance (Nashville to London):")
    print(f"  Distance: {dist:.2f} km (expected: ~6800 km)")
    print(f"  Proximity: {prox:.6f} (should be very close to 0)")
    
    # Test 4: Effect of gamma parameter
    print("\nTesting gamma parameter effect on proximity score:")
    for gamma in [0.01, 0.05, 0.1, 0.5]:
        prox = compute_proximity_score(lat1, lon1, lat2, lon2, gamma=gamma)
        print(f"  Nashville to Memphis with gamma={gamma}: {prox:.6f}")

if __name__ == "__main__":
    test_distance_functions()
