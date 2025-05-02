import networkx as nx
import pandas as pd
import numpy as np
from collections import defaultdict
import time
import matplotlib.pyplot as plt
import heapq
import re
import random
import os
import sys
import pickle
from datetime import datetime

# Import our module implementations
from Model.temporal_geo_filter import normalize_location  # We'll reimplement filtering logic
from Model.link_prediction import get_link_predictor


def debug_user_connectivity(graph, user_id):
    """
    Debug helper function to check a user's connectivity in the graph.

    Parameters:
    -----------
    graph : networkx.Graph
        The graph to check
    user_id : int
        The user ID to check

    Returns:
    --------
    dict
        Dictionary with connectivity information
    """
    info = {}

    # Check if user exists
    if user_id not in graph:
        info['exists'] = False
        info['message'] = f"User {user_id} not found in graph"
        return info

    info['exists'] = True

    # Get degree
    info['degree'] = graph.degree(user_id)

    # Get neighbors
    neighbors = list(graph.neighbors(user_id))
    info['num_neighbors'] = len(neighbors)
    info['sample_neighbors'] = neighbors[:5] if neighbors else []

    # Check 2-hop connectivity
    two_hop = set()
    for neighbor in neighbors:
        for n2 in graph.neighbors(neighbor):
            if n2 != user_id and n2 not in neighbors:
                two_hop.add(n2)

    info['num_two_hop'] = len(two_hop)
    info['sample_two_hop'] = list(two_hop)[:5] if two_hop else []

    return info


def extract_attendee_lists(event_attendees_file, filtered_events):
    """
    Extract attendee information for filtered events from event_attendees.csv.

    Parameters:
    -----------
    event_attendees_file : str
        Path to event_attendees.csv file
    filtered_events : pandas.DataFrame
        DataFrame of events after temporal and geographic filtering

    Returns:
    --------
    dict
        A dictionary mapping event IDs to dictionaries with 'yes' and 'maybe' attendee sets
    """
    print(f"Loading attendee data from {event_attendees_file}...")

    # Convert filtered event IDs to strings and create a set for faster lookup
    # We know from filtered_events that it uses 'event_id'
    filtered_event_ids = set(filtered_events['event_id'].astype(str))
    print(f"Looking for {len(filtered_event_ids)} filtered events")

    # Initialize the result dictionary
    event_attendees = {}

    # Process the attendees file
    try:
        # Read the file in chunks to handle large files
        chunk_size = 10000
        chunks_read = 0
        relevant_events_found = 0

        # We know from diagnostics that the CSV uses 'event' as column name
        for chunk in pd.read_csv(event_attendees_file, chunksize=chunk_size):
            chunks_read += 1

            # Filter the chunk to only include events that passed our filtering
            # Map from 'event' column in CSV to 'event_id' in filtered_events
            chunk = chunk[chunk['event'].astype(str).isin(filtered_event_ids)]

            # Process each relevant event
            for _, row in chunk.iterrows():
                event_id = str(row['event'])
                relevant_events_found += 1

                # Initialize sets for different attendee types
                yes_attendees = set()
                maybe_attendees = set()

                # Parse the space-delimited lists of user IDs
                if pd.notna(row.get('yes')) and row['yes'].strip():
                    yes_attendees = set(map(int, row['yes'].split()))

                if pd.notna(row.get('maybe')) and row['maybe'].strip():
                    maybe_attendees = set(map(int, row['maybe'].split()))

                # Store in our dictionary
                event_attendees[event_id] = {
                    'yes': yes_attendees,
                    'maybe': maybe_attendees
                }

            # Print progress every 10 chunks
            if chunks_read % 10 == 0:
                print(f"  Processed {chunks_read} chunks, found {relevant_events_found} relevant events")

    except Exception as e:
        import traceback
        print(f"Error processing attendee data: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        # Return what we've processed so far
        return event_attendees

    print(f"Completed processing attendee data. Found information for {len(event_attendees)} events.")

    # Debug: Print stats about users in events
    total_yes_users = set()
    total_maybe_users = set()

    for event_data in event_attendees.values():
        total_yes_users.update(event_data['yes'])
        total_maybe_users.update(event_data['maybe'])

    print(f"Found {len(total_yes_users)} unique 'yes' users across all events")
    print(f"Found {len(total_maybe_users)} unique 'maybe' users across all events")
    print(f"Total unique users: {len(total_yes_users.union(total_maybe_users))}")

    return event_attendees


def compute_social_scores_for_events(G, user_id, event_attendees, algorithm="katz",
                                     yes_weight=1.0, maybe_weight=0.3, **algorithm_params):
    """
    Compute social scores for events based on link prediction scores from a user to event attendees.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph
    user_id : int
        The ID of the user for whom we're computing event scores
    event_attendees : dict
        A dictionary mapping event IDs to dictionaries with 'yes' and 'maybe' attendee sets
    algorithm : str, optional
        The link prediction algorithm to use (default: "katz")
    yes_weight : float, optional
        Weight for confirmed attendees (default: 1.0)
    maybe_weight : float, optional
        Weight for maybe attendees (default: 0.3)
    **algorithm_params : dict
        Additional parameters to pass to the link predictor

    Returns:
    --------
    dict
        A dictionary mapping event IDs to their social scores
    dict
        A dictionary of details with link prediction scores for each event
    """
    # Extract all unique attendees from all events
    all_attendees = set()
    for event_data in event_attendees.values():
        all_attendees.update(event_data['yes'])
        all_attendees.update(event_data['maybe'])

    # Remove the user themselves from the target set
    if user_id in all_attendees:
        all_attendees.remove(user_id)

    print(f"Computing {algorithm} scores from user {user_id} to {len(all_attendees)} unique attendees")

    # Debug: Check user connectivity
    connectivity_info = debug_user_connectivity(G, user_id)
    print(f"User connectivity debug info:")
    for key, value in connectivity_info.items():
        print(f"  {key}: {value}")

    # Debug: Check if attendees exist in graph
    attendees_in_graph = sum(1 for a in all_attendees if a in G)
    print(f"Found {attendees_in_graph} attendees in the graph out of {len(all_attendees)} total attendees")

    if attendees_in_graph == 0:
        print("WARNING: None of the event attendees exist in the social graph!")
        print("This will result in all zero scores.")

    # Create link predictor using the factory
    predictor = get_link_predictor(algorithm, **algorithm_params)

    # Compute link prediction scores only for the relevant attendees
    start_time = time.time()
    link_scores = predictor.predict_links(
        G, user_id, target_nodes=all_attendees, verbose=True
    )
    elapsed_time = time.time() - start_time
    print(f"{algorithm} computation completed in {elapsed_time:.2f} seconds")

    # Debug: Check scores distribution
    if link_scores:
        scores_array = np.array(list(link_scores.values()))
        print(f"Score statistics: min={scores_array.min():.6f}, max={scores_array.max():.6f}, "
              f"mean={scores_array.mean():.6f}, nonzero={np.count_nonzero(scores_array)}")
    else:
        print("No scores were computed (empty result)")

    # For each event, compute the social score as the weighted sum of link prediction scores of its attendees
    social_scores = {}
    details = {}

    for event_id, attendee_data in event_attendees.items():
        yes_attendees = attendee_data['yes']
        maybe_attendees = attendee_data['maybe']

        # Skip if there are no attendees or only the user themselves
        if (len(yes_attendees) + len(maybe_attendees) <= 1) and (
                user_id in yes_attendees or user_id in maybe_attendees):
            social_scores[event_id] = 0.0
            details[event_id] = {'yes_score': 0.0, 'maybe_score': 0.0, 'total_score': 0.0}
            continue

        # Compute weighted scores for each attendee category
        yes_score = sum(
            link_scores.get(attendee, 0.0) for attendee in yes_attendees if attendee != user_id) * yes_weight
        maybe_score = sum(
            link_scores.get(attendee, 0.0) for attendee in maybe_attendees if attendee != user_id) * maybe_weight

        # Total social score is the sum of all weighted scores
        total_score = yes_score + maybe_score
        social_scores[event_id] = total_score

        # Store detailed breakdown
        details[event_id] = {
            'yes_score': yes_score,
            'maybe_score': maybe_score,
            'total_score': total_score,
            'yes_count': len(yes_attendees),
            'maybe_count': len(maybe_attendees),
            'top_yes_contributors': heapq.nlargest(
                min(3, len(yes_attendees)),
                [(attendee, link_scores.get(attendee, 0.0)) for attendee in yes_attendees if attendee != user_id],
                key=lambda x: x[1]
            ) if yes_attendees else [],
            'top_maybe_contributors': heapq.nlargest(
                min(3, len(maybe_attendees)),
                [(attendee, link_scores.get(attendee, 0.0)) for attendee in maybe_attendees if attendee != user_id],
                key=lambda x: x[1]
            ) if maybe_attendees else []
        }

    return social_scores, details


def analyze_social_scores(social_scores, details, filtered_events, top_n=10):
    """
    Analyze the social scores for events.

    Parameters:
    -----------
    social_scores : dict
        A dictionary mapping event IDs to their social scores
    details : dict
        A dictionary with detailed link prediction scores for each event
    filtered_events : pd.DataFrame
        DataFrame containing filtered event information
    top_n : int, optional
        Number of top events to show in the analysis

    Returns:
    --------
    pandas.DataFrame
        DataFrame of top events with social scores
    """
    if not social_scores:
        print("No social scores to analyze")
        return pd.DataFrame()

    print(f"\nSocial score analysis for {len(social_scores)} events:")

    # Basic statistics
    scores = list(social_scores.values())
    print(f"Score statistics:")
    print(f"  Min: {min(scores):.6f}")
    print(f"  Max: {max(scores):.6f}")
    print(f"  Mean: {np.mean(scores):.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    print(f"  Non-zero scores: {sum(1 for s in scores if s > 0)}/{len(scores)}")

    # Create a DataFrame with the scores
    score_df = pd.DataFrame({
        'event_id': list(social_scores.keys()),
        'social_score': list(social_scores.values())
    })

    # Merge with filtered events
    filtered_events['event_id'] = filtered_events['event_id'].astype(str)
    events_with_scores = pd.merge(
        filtered_events,
        score_df,
        on='event_id',
        how='inner'
    )

    # Sort by social score
    events_with_scores = events_with_scores.sort_values(by='social_score', ascending=False)

    # Top events by social score
    top_events = events_with_scores.head(top_n)
    print(f"\nTop {len(top_events)} events by social score:")

    for i, (_, event) in enumerate(top_events.iterrows(), 1):
        event_id = event['event_id']
        score = event['social_score']

        # Extract basic event info
        event_time = event['start_time']
        city = event['city'] if pd.notna(event['city']) else "Unknown"
        country = event['country'] if pd.notna(event['country']) else "Unknown"

        # Get detailed breakdown
        event_details = details.get(event_id, {})
        yes_score = event_details.get('yes_score', 0)
        maybe_score = event_details.get('maybe_score', 0)
        yes_count = event_details.get('yes_count', 0)
        maybe_count = event_details.get('maybe_count', 0)

        # Print event details
        print(f"{i}. Event {event_id} ({city}, {country}, {event_time})")
        print(f"   Social Score: {score:.6f} (yes: {yes_score:.6f}, maybe: {maybe_score:.6f})")
        print(f"   Attendees: {yes_count} confirmed, {maybe_count} maybe")

        # Show top contributors
        top_yes = event_details.get('top_yes_contributors', [])
        top_maybe = event_details.get('top_maybe_contributors', [])

        if top_yes:
            print(f"   Top confirmed attendees:")
            for attendee, link_score in top_yes:
                print(f"     User {attendee}: Score = {link_score:.6f}")

        if top_maybe:
            print(f"   Top 'maybe' attendees:")
            for attendee, link_score in top_maybe:
                print(f"     User {attendee}: Score = {link_score:.6f}")

    # Optional: create a histogram of social scores
    plt.figure(figsize=(10, 6))
    plt.hist(scores, bins=20, alpha=0.7, color='skyblue')
    plt.title('Distribution of Event Social Scores')
    plt.xlabel('Social Score')
    plt.ylabel('Number of Events')
    plt.grid(True, alpha=0.3)
    plt.savefig('social_score_distribution.png')
    print(f"\nSaved social score distribution histogram to 'social_score_distribution.png'")

    return events_with_scores


def recommend_events(user_id, users_file, events_file, graph_file, event_attendees_file,
                     yes_weight=1.0, maybe_weight=0.3, top_n=10, geo_filter=True, city_match_only=False,
                     algorithm="katz", **algorithm_params):
    """
    End-to-end event recommendation process using temporal, geographic, and social filtering.

    Parameters:
    -----------
    user_id : int
        The ID of the user to recommend events for
    users_file : str
        Path to users.csv file
    events_file : str
        Path to events.csv file
    graph_file : str
        Path to pre-built user-user graph pickle file
    event_attendees_file : str
        Path to event_attendees.csv file
    yes_weight : float, optional
        Weight for confirmed attendees (default: 1.0)
    maybe_weight : float, optional
        Weight for maybe attendees (default: 0.3)
    top_n : int, optional
        Number of top events to show (default: 10)
    geo_filter : bool, optional
        Whether to apply geographic filtering (default: True)
    city_match_only : bool, optional
        Whether to only match events in the same city (default: False)
    algorithm : str, optional
        Link prediction algorithm to use (default: "katz")
    **algorithm_params : dict
        Additional parameters for the link prediction algorithm

    Returns:
    --------
    pandas.DataFrame
        DataFrame of recommended events with social scores
    dict
        Dictionary of social scores for all events
    dict
        Dictionary with detailed scoring information for events
    """
    total_start_time = time.time()

    # Load users and events data (only once)
    print("Loading users and events data...")
    
    try:
        # Load users with meaningful columns
        users_df = pd.read_csv(users_file, usecols=['user_id', 'joinedAt', 'location'])
        # Convert joinedAt to datetime
        users_df['joinedAt'] = pd.to_datetime(users_df['joinedAt'], errors='coerce')
        # Normalize user locations
        users_df['normalized_location'] = users_df['location'].apply(
            lambda loc: normalize_location(loc) if pd.notna(loc) else '')
        # Set user_id as index for faster lookups
        users_df.set_index('user_id', inplace=True)
        
        # Load events
        events_df = pd.read_csv(events_file)
        # Convert start_time to datetime
        events_df['start_time'] = pd.to_datetime(events_df['start_time'], errors='coerce')
        # Drop rows with invalid dates
        events_df = events_df.dropna(subset=['start_time'])
        
        print(f"Loaded {len(users_df)} users and {len(events_df)} events")
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame(), {}, {}

    # Step 1: Filter events temporally and geographically
    print(f"Step 1: Filtering events for user {user_id}")
    filtered_events = filter_events_for_user_in_memory(
        user_id,
        users_df,
        events_df,
        geo_filter=geo_filter,
        city_match_only=city_match_only
    )

    if filtered_events.empty:
        print("No events found after filtering. Cannot proceed with recommendations.")
        return pd.DataFrame(), {}, {}

    # Step 2: Load the user-user graph
    print("\nStep 2: Loading user-user social graph")
    if os.path.exists(graph_file):
        try:
            # Use standard pickle (since that's how we saved it)
            with open(graph_file, 'rb') as f:
                user_graph = pickle.load(f)
            print(f"Loaded graph with {user_graph.number_of_nodes()} nodes and {user_graph.number_of_edges()} edges")
        except Exception as e:
            print(f"Error loading graph: {e}")
            print(f"Please rebuild the graph using user_graph_builder.py")
            return pd.DataFrame(), {}, {}
    else:
        print(f"Graph file {graph_file} not found. Please run user_graph_builder.py first.")
        return pd.DataFrame(), {}, {}

    # Step 3: Extract attendee information for filtered events
    print("\nStep 3: Extracting attendee information for filtered events")
    event_attendees = extract_attendee_lists(event_attendees_file, filtered_events)

    if not event_attendees:
        print("No attendee information found for filtered events. Cannot calculate social scores.")
        return filtered_events, {}, {}

    # Step 4: Create predictor and optimize parameters if needed
    print(f"\nStep 4: Setting up link prediction with {algorithm} algorithm")
    try:
        predictor = get_link_predictor(algorithm, **algorithm_params)

        # Optimize parameters if not explicitly provided
        if 'beta' not in algorithm_params and algorithm == "katz":
            print("Optimizing beta parameter for Katz computation")
            optimized_params = predictor.optimize_parameters(user_graph, verbose=True)
            # Update the predictor with optimized parameters
            predictor = get_link_predictor(algorithm, **optimized_params)
            # Remember the optimized parameter for later use
            algorithm_params.update(optimized_params)
            print(f"Using optimized parameters: {optimized_params}")
    except ValueError as e:
        print(f"Error with link prediction algorithm: {e}")
        print(f"Falling back to Katz algorithm")
        algorithm = "katz"
        predictor = get_link_predictor(algorithm)
        optimized_params = predictor.optimize_parameters(user_graph, verbose=True)
        algorithm_params.update(optimized_params)

    # Step 5: Compute social scores
    print(f"\nStep 5: Computing social scores for filtered events using {algorithm}")
    social_scores, details = compute_social_scores_for_events(
        user_graph,
        user_id,
        event_attendees,
        algorithm=algorithm,
        yes_weight=yes_weight,
        maybe_weight=maybe_weight,
        **algorithm_params
    )

    # Step 6: Analyze results and return recommendations
    print("\nStep 6: Analyzing social scores and generating recommendations")
    recommendations = analyze_social_scores(social_scores, details, filtered_events, top_n=top_n)

    total_time = time.time() - total_start_time
    print(f"\nRecommendation process completed in {total_time:.2f} seconds")

    return recommendations, social_scores, details


def filter_events_for_user_in_memory(user_id, users_df, events_df, geo_filter=True, city_match_only=False, verbose=True):
    """
    Filter events for a specific user based on temporal and geographic constraints using in-memory dataframes.
    A more efficient implementation that avoids repeated file reads.

    Parameters:
    -----------
    user_id : int
        The ID of the user
    users_df : pandas.DataFrame
        Pre-loaded users dataframe
    events_df : pandas.DataFrame
        Pre-loaded events dataframe
    geo_filter : bool, optional
        Whether to apply geographic filtering (default: True)
    city_match_only : bool, optional
        If True, only include events with exact city match (default: False)
    verbose : bool, optional
        Whether to print progress information (default: True)

    Returns:
    --------
    pandas.DataFrame
        A DataFrame containing filtered events relevant to the user
    """
    start_time = time.time()

    # Check if user exists in the dataframe
    if user_id not in users_df.index:
        if verbose:
            print(f"User {user_id} not found in the users dataframe.")
        return pd.DataFrame()

    # Extract user data
    user_data = users_df.loc[user_id]
    
    # Get user join date
    user_join_date = user_data.get('joinedAt')
    if pd.isna(user_join_date):
        if verbose:
            print(f"User {user_id} has no valid join date.")
        user_join_date = pd.Timestamp.min  # Use minimum date to include all events
    
    # Get user location information if not already normalized
    if 'normalized_location' in user_data:
        user_location = user_data['normalized_location']
    else:
        user_location = normalize_location(user_data.get('location', '')) if pd.notna(user_data.get('location')) else ''
    
    has_location = user_location is not None and user_location.strip() != ""
    
    if has_location:
        user_tokens = user_location.split()
        # First token is typically the city
        user_city = user_tokens[0] if user_tokens else ""
    else:
        user_tokens = []
        user_city = ""
    
    if verbose:
        print(f"User {user_id} joined at: {user_join_date}")
        print(f"User location: {user_location if has_location else 'None'}")
        if has_location:
            print(f"User location tokens: {user_tokens}")
    
    # Make sure events dataframe has datetime for start_time
    if not pd.api.types.is_datetime64_dtype(events_df['start_time']):
        events_df['start_time'] = pd.to_datetime(events_df['start_time'], errors='coerce')
        events_df = events_df.dropna(subset=['start_time'])  # Remove rows with invalid dates
    
    # 1. Temporal filtering
    filtered_events = events_df[events_df['start_time'] > user_join_date].copy()
    post_join_events = len(filtered_events)
    
    # 2. Geographic filtering
    if geo_filter and has_location and not filtered_events.empty:
        # Check if location data is already normalized
        if 'normalized_location' not in filtered_events.columns:
            # Combine city, state, country for filtering
            filtered_events['location'] = (
                filtered_events['city'].fillna('') + ' ' +
                filtered_events['state'].fillna('') + ' ' +
                filtered_events['country'].fillna('')
            )
            # Normalize locations
            filtered_events['normalized_location'] = filtered_events['location'].apply(normalize_location)
        
        # City matching (first token match)
        if city_match_only:
            # Extract first word from normalized locations if not already done
            if 'event_city' not in filtered_events.columns:
                filtered_events['event_city'] = filtered_events['normalized_location'].str.split().str[0]
            # Filter events in the same city
            geo_filtered = filtered_events[filtered_events['event_city'] == user_city]
        else:
            # Check for any token match using vectorized string operations
            match_mask = False
            for token in user_tokens:
                # Use string contains which is much faster than splitting and comparing
                match_mask = match_mask | filtered_events['normalized_location'].str.contains(
                    r'\b' + re.escape(token) + r'\b', regex=True, na=False)
            
            geo_filtered = filtered_events[match_mask]
        
        filtered_events = geo_filtered
    
    # Print final statistics
    total_time = time.time() - start_time
    if verbose:
        if geo_filter and has_location:
            print(f"\nFiltering results:")
            print(f"  Total events processed: {len(events_df)}")
            print(f"  Events after join date: {post_join_events} ({post_join_events / len(events_df):.1%})")
            print(f"  Geographically relevant events: {len(filtered_events)} ({len(filtered_events) / post_join_events:.1%} of post-join events)")
            print(f"  Total filtering: {len(filtered_events) / len(events_df):.1%} of original events kept")
        else:
            print(f"\nFiltering results:")
            print(f"  Total events processed: {len(events_df)}")
            print(f"  Events after join date: {len(filtered_events)} ({len(filtered_events) / len(events_df):.1%})")
        
        print(f"Total processing time: {total_time:.2f} seconds")
    
    return filtered_events


def select_random_user(users_file, graph_file=None, min_degree=1):
    """
    Select a random user ID from the users file, optionally ensuring they have connections.

    Parameters:
    -----------
    users_file : str
        Path to the users.csv file
    graph_file : str, optional
        If provided, will select a user with at least min_degree connections
    min_degree : int, optional
        Minimum number of connections the selected user should have

    Returns:
    --------
    int
        A randomly selected user ID
    """
    # Read just the user_id column to save memory
    users_df = pd.read_csv(users_file, usecols=['user_id'])

    # If graph file is provided, try to select a connected user
    if graph_file and os.path.exists(graph_file):
        try:
            print(f"Loading graph to find connected users...")
            with open(graph_file, 'rb') as f:
                graph = pickle.load(f)

            # Find users with sufficient connections
            connected_users = []
            max_to_check = 1000  # Limit how many users we check

            user_ids = users_df['user_id'].tolist()
            random.shuffle(user_ids)  # Randomize to avoid bias

            for i, user_id in enumerate(user_ids):
                if i >= max_to_check:
                    break

                if user_id in graph and graph.degree(user_id) >= min_degree:
                    connected_users.append(user_id)

                if len(connected_users) >= 10:  # Found enough candidates
                    break

            if connected_users:
                random_user = random.choice(connected_users)
                print(f"Selected connected user ID: {random_user} with degree {graph.degree(random_user)}")
                return random_user
            else:
                print(f"No users found with at least {min_degree} connections in first {max_to_check} checked")

        except Exception as e:
            print(f"Error loading graph or finding connected users: {e}")
            print("Falling back to completely random selection")

    # If we reach here, use the standard random selection
    random_user = random.choice(users_df['user_id'].tolist())
    print(f"Randomly selected user ID: {random_user}")
    return random_user


if __name__ == "__main__":
    # File paths - adjust as needed for your environment
    base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/"
    users_file = f"{base_path}users.csv"
    events_file = f"{base_path}events.csv"
    graph_file = f"{base_path}user_graph.gpickle"
    event_attendees_file = f"{base_path}event_attendees.csv"

    # Check if graph exists, exit if not found
    if not os.path.exists(graph_file):
        print(f"Pre-built graph not found at {graph_file}. Please run user_graph_builder.py first.")
        print(f"Example command: python user_graph_builder.py")
        sys.exit(1)

    # Get a specific user ID if provided as command line argument
    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
            print(f"Using user ID from command line: {user_id}")
        except ValueError:
            print(f"Invalid user ID: {sys.argv[1]}")
            sys.exit(1)
    else:
        # Select a random user with at least 5 connections
        user_id = select_random_user(users_file, graph_file, min_degree=5)

    # user_id = 3464841089  # Uncomment to use a specific user ID

    # Generate recommendations
    recommendations, social_scores, details = recommend_events(
        user_id,
        users_file,
        events_file,
        graph_file,
        event_attendees_file,
        yes_weight=1.0,  # Weight for confirmed attendees
        maybe_weight=0.3,  # Weight for maybe attendees
        top_n=10,  # Show top 10 recommendations
        geo_filter=True,  # Apply geographic filtering
        city_match_only=False,  # Don't restrict to exact city match
        algorithm="katz",  # Use Katz algorithm
        max_depth=3,  # Maximum path length
        threshold=1e-5  # Minimum contribution threshold
    )