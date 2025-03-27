import pandas as pd
import numpy as np
from collections import defaultdict
from datetime import datetime
from math import radians, cos, sin, asin, sqrt

# Load all necessary data files
def load_data(data_dir=None):
    """
    Load all necessary data files
    """
    import os

    # Default to parent directory/Dataset if not specified
    if data_dir is None:
        # Go up one level from the current directory, then into Dataset
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Dataset')

    # Print the directory we're using for debugging
    print(f"Loading data from: {data_dir}")

    # Load member data - using the exact filenames from your directory
    members_df = pd.read_csv(os.path.join(data_dir, 'meta_members.csv'))

    # Load events data
    events_df = pd.read_csv(os.path.join(data_dir, 'meta_events.csv'))

    # Load groups data
    groups_df = pd.read_csv(os.path.join(data_dir, 'meta_groups.csv'))

    # Load RSVPs data
    rsvps_df = pd.read_csv(os.path.join(data_dir, 'rsvps.csv'))

    # Load member edges (social connections)
    member_edges_df = pd.read_csv(os.path.join(data_dir, 'member_edges_sampled.csv'))

    # Load member-to-group edges
    member_group_df = pd.read_csv(os.path.join(data_dir, 'member_to_group_edges.csv'))

    return members_df, events_df, groups_df, rsvps_df, member_edges_df, member_group_df

# Create social network graph
def create_social_network(member_edges_df):
    social_network = defaultdict(list)
    
    for _, row in member_edges_df.iterrows():
        member1 = row['member1']
        member2 = row['member2']
        weight = row['weight']
        
        social_network[member1].append((member2, weight))
        social_network[member2].append((member1, weight))
    
    return social_network

# Create user profile with preferences
def create_user_profiles(members_df, rsvps_df, events_df, groups_df, member_group_df):
    user_profiles = {}
    
    # Map group_id to category
    group_categories = {row['group_id']: row['category_name'] for _, row in groups_df.iterrows()}
    
    # Map event_id to group_id
    event_groups = {str(row['event_id']): row['group_id'] for _, row in events_df.iterrows() if pd.notna(row['event_id'])}
    
    # Extract event times
    event_times = {}
    for _, row in events_df.iterrows():
        if pd.notna(row['time']):
            try:
                date_time = datetime.strptime(row['time'], '%Y-%m-%d %H:%M:%S')
                event_times[str(row['event_id'])] = {
                    'hour': date_time.hour,
                    'day_of_week': date_time.weekday(),
                    'month': date_time.month
                }
            except:
                pass
    
    # First create a base profile for each member
    for _, row in members_df.iterrows():
        member_id = row['member_id']
        user_profiles[member_id] = {
            'location': {
                'lat': row['lat'] if pd.notna(row['lat']) else None,
                'lon': row['lon'] if pd.notna(row['lon']) else None,
                'city': row['city'] if pd.notna(row['city']) else None,
                'state': row['state'] if pd.notna(row['state']) else None,
            },
            'category_preferences': defaultdict(int),
            'time_preferences': {
                'hour': defaultdict(int),
                'day_of_week': defaultdict(int)
            },
            'events_attended': set(),
            'groups_joined': set()
        }
    
    # Add category preferences based on group membership
    for _, row in member_group_df.iterrows():
        member_id = row['member_id']
        group_id = row['group_id']
        weight = row['weight']
        
        if member_id not in user_profiles:
            continue
            
        user_profiles[member_id]['groups_joined'].add(group_id)
        
        category = group_categories.get(group_id)
        if category:
            user_profiles[member_id]['category_preferences'][category] += weight
    
    # Add preferences based on event attendance
    for _, row in rsvps_df.iterrows():
        member_id = row['member_id']
        event_id = str(row['event_id'])
        
        if member_id not in user_profiles:
            continue
            
        user_profiles[member_id]['events_attended'].add(event_id)
        
        # Update category preferences
        group_id = event_groups.get(event_id)
        if group_id:
            category = group_categories.get(group_id)
            if category:
                user_profiles[member_id]['category_preferences'][category] += 1
        
        # Update time preferences
        if event_id in event_times:
            time_data = event_times[event_id]
            user_profiles[member_id]['time_preferences']['hour'][time_data['hour']] += 1
            user_profiles[member_id]['time_preferences']['day_of_week'][time_data['day_of_week']] += 1
    
    # Normalize preferences
    for member_id, profile in user_profiles.items():
        # Normalize category preferences
        total_category_weight = sum(profile['category_preferences'].values())
        if total_category_weight > 0:
            for category in profile['category_preferences']:
                profile['category_preferences'][category] /= total_category_weight
        
        # Normalize time preferences
        for time_type in ['hour', 'day_of_week']:
            total_time_weight = sum(profile['time_preferences'][time_type].values())
            if total_time_weight > 0:
                for time_value in profile['time_preferences'][time_type]:
                    profile['time_preferences'][time_type][time_value] /= total_time_weight
    
    return user_profiles

# Calculate Haversine distance between two points
def haversine_distance(lat1, lon1, lat2, lon2):
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    r = 6371  # Radius of earth in kilometers
    
    return c * r

# Function to recommend events
def recommend_events(user_id, user_profiles, events_df, groups_df, social_network, rsvps_df, top_n=10):
    print("Starting optimized recommendation process...")

    # Get the user profile
    if user_id not in user_profiles:
        return []

    user_profile = user_profiles[user_id]
    events_attended = user_profile['events_attended']
    print(f"User has attended {len(events_attended)} events previously")

    # Get user's location
    user_lat = user_profile['location']['lat']
    user_lon = user_profile['location']['lon']

    # OPTIMIZATION 1: Create fast lookup dictionaries
    print("Building lookup tables...")

    # Map group_id to category - do this once
    group_categories = {row['group_id']: row['category_name'] for _, row in groups_df.iterrows()}

    # Map group_id to group_name - do this once
    group_names = {row['group_id']: row['group_name'] for _, row in groups_df.iterrows()}

    # OPTIMIZATION 2: Pre-compute user's friends
    print("Finding user's friends...")
    friends = set(friend_id for friend_id, _ in social_network.get(user_id, []))
    print(f"User has {len(friends)} friends")

    # OPTIMIZATION 3: Efficiently build event attendees lookup
    print("Building event attendance lookup...")
    event_attendees = defaultdict(set)

    # Group RSVPs by event_id for faster processing
    if not rsvps_df.empty:
        event_attendee_groups = rsvps_df.groupby('event_id')

        for event_id, group_data in event_attendee_groups:
            event_attendees[str(event_id)] = set(group_data['member_id'])

    # OPTIMIZATION 4: Find events attended by friends more efficiently
    friends_events = set()
    for event_id, attendees in event_attendees.items():
        if any(friend in attendees for friend in friends):
            friends_events.add(event_id)

    print(f"Found {len(friends_events)} events attended by friends")

    # OPTIMIZATION 5: Pre-filter events if possible (e.g., only future events)
    # Uncomment if you want to filter by date
    # current_date = pd.to_datetime('2017-10-01')  # Change to your reference date
    # events_df = events_df[pd.to_datetime(events_df['time'], errors='coerce') > current_date]

    # OPTIMIZATION 6: Pre-parse event times
    print("Parsing event times...")
    event_times = {}
    for _, event in events_df.iterrows():
        event_id = str(event['event_id'])
        if pd.notna(event['time']):
            try:
                date_time = datetime.strptime(event['time'], '%Y-%m-%d %H:%M:%S')
                event_times[event_id] = {
                    'hour': date_time.hour,
                    'day_of_week': date_time.weekday()
                }
            except:
                pass

    # Calculate scores for each event
    print(f"Calculating scores for {len(events_df)} events...")
    event_scores = []

    for _, event in events_df.iterrows():
        event_id = str(event['event_id'])

        # Skip events that the user has already attended
        if event_id in events_attended:
            continue

        group_id = event['group_id']

        # 1. Social Factor: Friends attending the event
        social_score = 0
        if event_id in event_attendees:
            attendees = event_attendees[event_id]
            mutual_friends = set(friends) & attendees
            social_score = len(mutual_friends) / max(1, len(friends))

        # 2. Category Preference
        category_score = 0
        category = group_categories.get(group_id)
        if category:
            category_score = user_profile['category_preferences'].get(category, 0)

        # 3. Location Factor (placeholder)
        location_score = 0

        # 4. Time Preference - use pre-parsed times
        time_score = 0
        if event_id in event_times:
            time_data = event_times[event_id]
            hour_preference = user_profile['time_preferences']['hour'].get(time_data['hour'], 0)
            day_preference = user_profile['time_preferences']['day_of_week'].get(time_data['day_of_week'], 0)
            time_score = (hour_preference + day_preference) / 2

        # Combine scores with weights
        final_score = (
                0.4 * social_score +
                0.3 * category_score +
                0.1 * location_score +
                0.2 * time_score
        )

        event_info = {
            'event_id': event_id,
            'name': event['name'],
            'time': event['time'],
            'group_id': group_id,
            'group_name': group_names.get(group_id, "Unknown Group"),
            'category': category,
            'score': final_score,
            'social_score': social_score,
            'category_score': category_score,
            'time_score': time_score,
            'location_score': location_score,
            'num_friends_attending': len(
                set(friends) & event_attendees.get(event_id, set())) if event_id in event_attendees else 0,
            'total_attendees': len(event_attendees.get(event_id, set()))
        }

        event_scores.append(event_info)

    print(f"Generated scores for {len(event_scores)} events")

    # Sort events by score and return top N
    sorted_events = sorted(event_scores, key=lambda x: x['score'], reverse=True)
    return sorted_events[:top_n]

# Main function to run the recommendation system
def main():
    print("Loading data...")
    members_df, events_df, groups_df, rsvps_df, member_edges_df, member_group_df = load_data()
    
    print("Creating social network...")
    social_network = create_social_network(member_edges_df)
    
    print("Building user profiles...")
    user_profiles = create_user_profiles(members_df, rsvps_df, events_df, groups_df, member_group_df)
    
    # Example: Get recommendations for a specific user
    # Pick an active user from the dataset
    active_users = rsvps_df['member_id'].value_counts().head(10).index.tolist()
    
    if active_users:
        sample_user_id = active_users[0]
        print(f"\nGenerating recommendations for user ID {sample_user_id}...")
        recommendations = recommend_events(sample_user_id, user_profiles, events_df, groups_df, social_network, rsvps_df)
        
        print(f"\nTop {len(recommendations)} event recommendations:")
        for i, event in enumerate(recommendations, 1):
            print(f"{i}. {event['name']} (Score: {event['score']:.4f})")
            print(f"   Group: {event['group_name']}")
            print(f"   Category: {event['category']}")
            print(f"   Time: {event['time']}")
            print(f"   Friends attending: {event['num_friends_attending']}")
            print(f"   Total attendees: {event['total_attendees']}")
            print()
    else:
        print("No active users found")
    
    # For cold start users (users with few or no events)
    cold_start_users = [user_id for user_id, profile in user_profiles.items() 
                       if len(profile['events_attended']) < 3]
    
    if cold_start_users:
        cold_start_user_id = cold_start_users[0]
        print(f"\nGenerating recommendations for cold-start user ID {cold_start_user_id}...")
        cold_start_recommendations = recommend_events(cold_start_user_id, user_profiles, events_df, groups_df, social_network, rsvps_df)
        
        print(f"\nTop {len(cold_start_recommendations)} event recommendations for cold-start user:")
        for i, event in enumerate(cold_start_recommendations, 1):
            print(f"{i}. {event['name']} (Score: {event['score']:.4f})")
            print(f"   Group: {event['group_name']}")
            print(f"   Category: {event['category']}")
            print(f"   Time: {event['time']}")
            print(f"   Friends attending: {event['num_friends_attending']}")
            print(f"   Total attendees: {event['total_attendees']}")
            print()

if __name__ == "__main__":
    main()
