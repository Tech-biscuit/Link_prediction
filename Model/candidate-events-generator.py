import pandas as pd
import numpy as np
from datetime import datetime

def generate_candidate_events(user_id, member_group_file, events_file, groups_file=None, 
                             min_weight=0, max_events=None, future_only=False):
    """
    Generate a set of candidate events (E_c) for a given user by leveraging 
    their group memberships.
    
    Parameters:
    -----------
    user_id : int
        The ID of the user for whom we're generating candidate events
    member_group_file : str
        Path to the member_to_group_edges.csv file
    events_file : str
        Path to the meta_events.csv file
    groups_file : str, optional
        Path to the meta_groups.csv file for additional group metadata
    min_weight : int, optional
        Minimum weight threshold for including a group's events (filters low engagement)
    max_events : int, optional
        Maximum number of candidate events to return
    future_only : bool, optional
        If True, only include events with dates in the future
        
    Returns:
    --------
    pandas.DataFrame
        A DataFrame containing the candidate events
    dict
        A dictionary mapping event_ids to attending members for downstream Katz calculation
    """
    
    # Step 1: Load and filter the member-to-group data for the user
    try:
        member_group_df = pd.read_csv(member_group_file)
        # Filter to get only rows for the specified user
        user_groups_df = member_group_df[member_group_df['member_id'] == user_id]
        
        # Apply weight threshold if specified
        if min_weight > 0:
            user_groups_df = user_groups_df[user_groups_df['weight'] >= min_weight]
            
        # Create a set of groups the user is a member of (G_u)
        user_groups = set(user_groups_df['group_id'])
        
        print(f"User {user_id} is a member of {len(user_groups)} groups")
    except Exception as e:
        print(f"Error loading or processing member-group data: {e}")
        return pd.DataFrame(), {}
    
    # If the user isn't a member of any groups, return an empty DataFrame
    if len(user_groups) == 0:
        print(f"No groups found for user {user_id}")
        return pd.DataFrame(), {}
    
    # Step 2: Load events data and identify candidate events
    try:
        events_df = pd.read_csv(events_file)
        # Filter events to those hosted by groups the user is a member of
        candidate_events = events_df[events_df['group_id'].isin(user_groups)]
        
        # Filter for future events if requested
        if future_only and 'time' in events_df.columns:
            try:
                # Convert 'time' column to datetime
                candidate_events['time'] = pd.to_datetime(candidate_events['time'])
                # Filter for future events
                current_time = pd.Timestamp.now()
                candidate_events = candidate_events[candidate_events['time'] > current_time]
            except Exception as e:
                print(f"Error filtering future events: {e}")
        
        print(f"Found {len(candidate_events)} candidate events from {len(user_groups)} groups")
    except Exception as e:
        print(f"Error loading or processing events data: {e}")
        return pd.DataFrame(), {}
    
    # Step 3: Enhance candidate selection using group weights
    if len(candidate_events) > 0:
        # Merge with user_groups_df to get the weights for each group
        user_groups_df = user_groups_df[['group_id', 'weight']]
        # Merge on group_id to add the user's weight for each group to the events
        candidate_events = pd.merge(
            candidate_events,
            user_groups_df,
            on='group_id',
            how='left'
        )
        
        # Sort events by the weight (user's engagement with the group)
        candidate_events = candidate_events.sort_values(by='weight', ascending=False)
    
    # Step 4: Optional - If groups_file is provided, add group metadata
    if groups_file and len(candidate_events) > 0:
        try:
            groups_df = pd.read_csv(groups_file)
            # Merge with groups_df to add group metadata
            candidate_events = pd.merge(
                candidate_events,
                groups_df[['group_id', 'group_name', 'category_name']],
                on='group_id',
                how='left'
            )
        except Exception as e:
            print(f"Error loading or processing groups data: {e}")
    
    # Limit the number of events if specified
    if max_events and len(candidate_events) > max_events:
        candidate_events = candidate_events.head(max_events)
    
    # For each candidate event, identify attendees for Katz calculations
    event_attendees = {}
    if len(candidate_events) > 0:
        try:
            # Load RSVPs data if it exists
            rsvps_file = member_group_file.replace('member_to_group_edges.csv', 'rsvps.csv')
            rsvps_df = pd.read_csv(rsvps_file)
            
            # Get all event IDs from candidate events
            event_ids = set(candidate_events['event_id'].astype(str))
            
            # Filter RSVPs to only those for candidate events
            event_rsvps = rsvps_df[rsvps_df['event_id'].astype(str).isin(event_ids)]
            
            # Group by event_id and create dictionary of attendees
            for event_id, group in event_rsvps.groupby('event_id'):
                event_attendees[str(event_id)] = set(group['member_id'])
                
            print(f"Loaded attendee data for {len(event_attendees)} events")
        except Exception as e:
            print(f"Warning: Could not load RSVP data: {e}")
            print("Proceeding without attendee information")
    
    return candidate_events, event_attendees

def analyze_candidate_events(candidate_events, event_attendees, user_id, limit=5):
    """
    Analyze the candidate events and provide statistics.
    
    Parameters:
    -----------
    candidate_events : pandas.DataFrame
        The DataFrame of candidate events
    event_attendees : dict
        Dictionary mapping event IDs to sets of attendee IDs
    user_id : int
        The ID of the user
    limit : int, optional
        Number of sample events to display
        
    Returns:
    --------
    None
    """
    if len(candidate_events) == 0:
        print(f"No candidate events found for user {user_id}")
        return
    
    print(f"\nCandidate events for user {user_id}:")
    print(f"Total candidate events: {len(candidate_events)}")
    
    # Print event count by group
    if 'group_id' in candidate_events.columns:
        group_counts = candidate_events['group_id'].value_counts()
        print(f"Events come from {len(group_counts)} distinct groups")
        print("Top groups by event count:")
        for group_id, count in group_counts.head(3).items():
            group_name = ""
            if 'group_name' in candidate_events.columns:
                group_df = candidate_events[candidate_events['group_id'] == group_id]
                if len(group_df) > 0 and pd.notna(group_df['group_name'].iloc[0]):
                    group_name = f" ({group_df['group_name'].iloc[0]})"
            print(f"  Group {group_id}{group_name}: {count} events")
    
    # Print weight statistics
    if 'weight' in candidate_events.columns:
        print("\nWeight distribution (user's engagement with groups):")
        print(f"  Min weight: {candidate_events['weight'].min()}")
        print(f"  Max weight: {candidate_events['weight'].max()}")
        print(f"  Mean weight: {candidate_events['weight'].mean():.2f}")
    
    # Print time statistics if available
    if 'time' in candidate_events.columns and pd.api.types.is_datetime64_any_dtype(candidate_events['time']):
        min_time = candidate_events['time'].min()
        max_time = candidate_events['time'].max()
        print("\nTime range:")
        print(f"  Earliest event: {min_time}")
        print(f"  Latest event: {max_time}")
    
    # Print attendee statistics
    if event_attendees:
        attendee_counts = {event_id: len(attendees) for event_id, attendees in event_attendees.items()}
        if attendee_counts:
            print("\nAttendee statistics:")
            counts = list(attendee_counts.values())
            print(f"  Min attendees: {min(counts)}")
            print(f"  Max attendees: {max(counts)}")
            print(f"  Average attendees: {sum(counts)/len(counts):.2f}")
            print(f"  Total potential user-attendee pairs for Katz: {sum(counts)}")
    
    # Print a sample of events
    print(f"\nSample of {min(limit, len(candidate_events))} candidate events:")
    sample_columns = ['event_id', 'group_id', 'name', 'weight']
    if 'group_name' in candidate_events.columns:
        sample_columns.append('group_name')
    if 'category_name' in candidate_events.columns:
        sample_columns.append('category_name')
    if 'time' in candidate_events.columns:
        sample_columns.append('time')
        
    print(candidate_events[sample_columns].head(limit))

def main():
    """
    Main function to demonstrate candidate event generation.
    """
    # File paths - adjust as needed for your environment
    base_path = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/'
    member_group_file = f'{base_path}member_to_group_edges.csv'
    events_file = f'{base_path}meta_events.csv'
    groups_file = f'{base_path}meta_groups.csv'
    
    # Pick a user ID from the dataset
    user_id = 2069  # Example user ID, can be any valid user ID from your dataset
    
    # Generate candidate events for the user
    print(f"Generating candidate events for user {user_id}...")
    candidate_events, event_attendees = generate_candidate_events(
        user_id, 
        member_group_file, 
        events_file, 
        groups_file,
        min_weight=1,      # Only include groups with weight >= 1
        max_events=100,    # Limit to 100 events
        future_only=False  # Include past events too (set to True for only upcoming events)
    )
    
    # Analyze the candidate events
    analyze_candidate_events(candidate_events, event_attendees, user_id)
    
    print("\nCandidate event generation complete!")
    print("These events can now be used for targeted Katz calculations.")
    
    return candidate_events, event_attendees

if __name__ == "__main__":
    main()
