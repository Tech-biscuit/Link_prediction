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

# Add imports for other scoring components
from Model.interest_overlap import compute_interest_scores, build_user_profiles, InterestParams
from Model.temporal_overlap import time_compat_scores
from Model.demographics_module import compute_demographics_scores, load_user_demographics, build_event_profiles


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

    # Ensure we use local neighborhood optimization for the user
    if 'local' not in algorithm_params:
        algorithm_params['local'] = True
        print(f"ENABLED local neighborhood optimization for user {user_id}")
    
    # Pass user_id to the link predictor to enable local optimization
    algorithm_params['user_id'] = user_id
    
    # Set default parameters for better connectivity if not provided
    if 'max_depth' not in algorithm_params:
        algorithm_params['max_depth'] = 4
        print(f"Setting default max_depth={algorithm_params['max_depth']} for better path coverage")
        
    if 'threshold' not in algorithm_params:
        algorithm_params['threshold'] = 1e-6
        print(f"Setting default threshold={algorithm_params['threshold']} to reduce pruning")
        
    if 'beta' not in algorithm_params:
        algorithm_params['beta'] = 0.015
        print(f"Setting default beta={algorithm_params['beta']} for stronger path contribution")

    # Create link predictor using the factory with user-specific optimization
    predictor = get_link_predictor(algorithm, **algorithm_params)

    # Compute link prediction scores only for the relevant attendees
    start_time = time.time()
    print(f"Running link prediction with parameters: {algorithm_params}")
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
        
        # Additional debug info for the optimization
        print(f"Link prediction reached {np.count_nonzero(scores_array)}/{len(scores_array)} target nodes")
        if np.count_nonzero(scores_array) == 0:
            print("WARNING: No connections found. Local optimization may need parameter adjustments.")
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


def compute_interest_scores_for_events(user_id, filtered_events, train_file, events_file):
    """
    Compute interest scores for filtered events based on content overlap.

    Parameters:
    -----------
    user_id : int
        The ID of the user for whom we're computing interest scores
    filtered_events : pandas.DataFrame
        DataFrame of filtered events
    train_file : str
        Path to the training data file with user interests
    events_file : str
        Path to the events data file with content features

    Returns:
    --------
    dict
        A dictionary mapping event IDs to their interest scores
    """
    print(f"\nComputing interest scores for user {user_id}")
    start_time = time.time()

    # Load training data and events
    train_df = pd.read_csv(train_file)
    events_df = pd.read_csv(events_file)

    # Initialize parameters for interest scoring
    params = InterestParams(
        decay_half_life_days=30.0,
        weighting="tfidf",
        now=datetime.utcnow()
    )

    # Build user profiles from training data
    user_profiles = build_user_profiles(train_df, events_df, params, verbose=True)

    # Compute interest scores for filtered events
    if not filtered_events.empty:
        interest_scores = compute_interest_scores(
            user_id, user_profiles, filtered_events, params, verbose=True
        )
    else:
        interest_scores = {}
        print("No filtered events to score")

    elapsed_time = time.time() - start_time
    print(f"Interest score computation completed in {elapsed_time:.2f} seconds")

    return interest_scores


def compute_temporal_scores_for_events(user_id, filtered_events, train_file, events_file):
    """
    Compute temporal compatibility scores for filtered events.

    Parameters:
    -----------
    user_id : int
        The ID of the user for whom we're computing temporal scores
    filtered_events : pandas.DataFrame
        DataFrame of filtered events
    train_file : str
        Path to training data with user's past "yes" events
    events_file : str
        Path to events data file

    Returns:
    --------
    dict
        A dictionary mapping event IDs to their temporal compatibility scores
    """
    print(f"\nComputing temporal compatibility scores for user {user_id}")
    start_time = time.time()

    # Load training data for user's past "yes" events
    train_df = pd.read_csv(train_file)
    events_df = pd.read_csv(events_file)

    # Filter training data for this user's "yes" responses
    user_yes_events = train_df[(train_df['user'] == user_id) & (train_df['interested'] == 1)]

    # Get past "yes" events with their details
    past_yes_events = []
    if not user_yes_events.empty:
        # Convert event IDs to strings to match with events dataframe
        user_yes_events['event'] = user_yes_events['event'].astype(str)
        events_df['event_id'] = events_df['event_id'].astype(str)
        
        # Join with events to get full details
        for _, row in user_yes_events.iterrows():
            event_id = row['event']
            event_data = events_df[events_df['event_id'] == event_id]
            
            if not event_data.empty:
                event_dict = event_data.iloc[0].to_dict()
                event_dict['timestamp'] = row['timestamp']  # Add interaction timestamp
                past_yes_events.append(event_dict)

    print(f"Found {len(past_yes_events)} past 'yes' events for user {user_id}")

    # Convert filtered events to list of dictionaries for scoring
    candidate_events = []
    for _, row in filtered_events.iterrows():
        candidate_events.append(row.to_dict())

    # Compute temporal compatibility scores
    temporal_scores = time_compat_scores(
        user_id, past_yes_events, candidate_events, λ=1.0, verbose=True
    )

    elapsed_time = time.time() - start_time
    print(f"Temporal score computation completed in {elapsed_time:.2f} seconds")

    return temporal_scores


def compute_demographic_scores_for_events(user_id, filtered_events, users_file, event_attendees):
    """
    Compute demographic compatibility scores for filtered events.

    Parameters:
    -----------
    user_id : int
        The ID of the user for whom we're computing demographic scores
    filtered_events : pandas.DataFrame
        DataFrame of filtered events
    users_file : str
        Path to users.csv with demographic information
    event_attendees : dict
        Dictionary mapping event IDs to attendee information

    Returns:
    --------
    dict
        A dictionary mapping event IDs to their demographic scores
    """
    print(f"\nComputing demographic scores for user {user_id}")
    start_time = time.time()

    # Load user demographics
    user_demo_df, languages = load_user_demographics(
        users_file, top_n_languages=10, current_year=2025
    )

    # Build event demographic profiles
    event_profiles = build_event_profiles(
        filtered_events, event_attendees, user_demo_df, languages
    )

    # Get list of event IDs
    event_ids = filtered_events['event_id'].astype(str).tolist()

    # Compute demographic scores
    demographic_scores = compute_demographics_scores(
        user_id, event_ids, user_demo_df, event_profiles, languages,
        w_age=0.7, w_lang=0.3
    )

    elapsed_time = time.time() - start_time
    print(f"Demographic score computation completed in {elapsed_time:.2f} seconds")

    return demographic_scores


def combine_scores(social_scores, interest_scores, temporal_scores, demographic_scores, 
                   w_social=0.4, w_interest=0.3, w_temporal=0.2, w_demographic=0.1,
                   min_score_threshold=0.0):
    """
    Combine different score components into a single ranking score.

    Parameters:
    -----------
    social_scores : dict
        Dictionary mapping event IDs to social scores
    interest_scores : dict
        Dictionary mapping event IDs to interest scores
    temporal_scores : dict
        Dictionary mapping event IDs to temporal scores
    demographic_scores : dict
        Dictionary mapping event IDs to demographic scores
    w_social : float, optional
        Weight for social score (default: 0.4)
    w_interest : float, optional
        Weight for interest score (default: 0.3)
    w_temporal : float, optional
        Weight for temporal score (default: 0.2)
    w_demographic : float, optional
        Weight for demographic score (default: 0.1)
    min_score_threshold : float, optional
        Minimum score threshold to include (default: 0.0)

    Returns:
    --------
    dict
        Dictionary mapping event IDs to combined scores
    dict
        Dictionary with detailed component scores for each event
    """
    print(f"\nCombining scores with weights: social={w_social}, interest={w_interest}, "
          f"temporal={w_temporal}, demographic={w_demographic}")

    # Normalize weights to sum to 1.0
    total_weight = w_social + w_interest + w_temporal + w_demographic
    if total_weight != 1.0:
        w_social /= total_weight
        w_interest /= total_weight
        w_temporal /= total_weight
        w_demographic /= total_weight
        print(f"Normalized weights to sum to 1.0: social={w_social:.4f}, interest={w_interest:.4f}, "
              f"temporal={w_temporal:.4f}, demographic={w_demographic:.4f}")

    # Collect all unique event IDs
    all_event_ids = set()
    all_event_ids.update(social_scores.keys())
    all_event_ids.update(interest_scores.keys())
    all_event_ids.update(temporal_scores.keys())
    all_event_ids.update(demographic_scores.keys())

    # Combine scores
    combined_scores = {}
    score_details = {}

    for event_id in all_event_ids:
        # Get component scores (default to 0.0 if missing)
        social = social_scores.get(event_id, 0.0)
        interest = interest_scores.get(event_id, 0.0)
        temporal = temporal_scores.get(event_id, 0.0)
        demographic = demographic_scores.get(event_id, 0.0)

        # Compute weighted sum
        combined_score = (
            w_social * social +
            w_interest * interest +
            w_temporal * temporal +
            w_demographic * demographic
        )

        # Apply threshold
        if combined_score >= min_score_threshold:
            combined_scores[event_id] = combined_score
            score_details[event_id] = {
                'combined_score': combined_score,
                'social_score': social,
                'interest_score': interest,
                'temporal_score': temporal,
                'demographic_score': demographic
            }

    print(f"Combined {len(combined_scores)} events with scores above threshold {min_score_threshold}")

    # Print score statistics
    if combined_scores:
        scores = list(combined_scores.values())
        component_stats = {
            'social': list(social_scores.values()) if social_scores else [0],
            'interest': list(interest_scores.values()) if interest_scores else [0],
            'temporal': list(temporal_scores.values()) if temporal_scores else [0],
            'demographic': list(demographic_scores.values()) if demographic_scores else [0],
            'combined': scores
        }

        print("\nScore statistics:")
        for component, values in component_stats.items():
            if values:
                print(f"  {component.capitalize()}: min={min(values):.4f}, max={max(values):.4f}, "
                      f"mean={np.mean(values):.4f}, nonzero={sum(1 for v in values if v > 0)}/{len(values)}")

    return combined_scores, score_details


def analyze_combined_scores(combined_scores, score_details, filtered_events, top_n=10, save_visualizations=True):
    """
    Analyze combined scores and return top events with details.

    Parameters:
    -----------
    combined_scores : dict
        Dictionary mapping event IDs to combined scores
    score_details : dict
        Dictionary with detailed component scores for each event
    filtered_events : pandas.DataFrame
        DataFrame of filtered events
    top_n : int, optional
        Number of top events to show (default: 10)
    save_visualizations : bool, optional
        Whether to save visualization plots (default: True)

    Returns:
    --------
    pandas.DataFrame
        DataFrame of events with scores, sorted by combined score
    """
    if not combined_scores:
        print("No combined scores to analyze")
        return pd.DataFrame()

    print(f"\nCombined score analysis for {len(combined_scores)} events:")

    # Basic statistics
    scores = list(combined_scores.values())
    print(f"Score statistics:")
    print(f"  Min: {min(scores):.6f}")
    print(f"  Max: {max(scores):.6f}")
    print(f"  Mean: {np.mean(scores):.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    print(f"  Non-zero scores: {sum(1 for s in scores if s > 0)}/{len(scores)}")

    # Create a DataFrame with the scores
    score_df = pd.DataFrame({
        'event_id': list(combined_scores.keys()),
        'combined_score': list(combined_scores.values())
    })

    # Add component scores
    for event_id, details in score_details.items():
        for component, score in details.items():
            if component != 'combined_score':  # Skip the combined score which we already added
                score_df.loc[score_df['event_id'] == event_id, component] = score

    # Merge with filtered events
    filtered_events['event_id'] = filtered_events['event_id'].astype(str)
    events_with_scores = pd.merge(
        filtered_events,
        score_df,
        on='event_id',
        how='inner'
    )

    # Sort by combined score
    events_with_scores = events_with_scores.sort_values(by='combined_score', ascending=False)

    if save_visualizations:
        # Save top events visualization
        plt.figure(figsize=(12, 8))

        top_events = events_with_scores.head(min(top_n, len(events_with_scores)))
        components = ['social_score', 'interest_score', 'temporal_score', 'demographic_score']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

        indices = np.arange(len(top_events))
        bar_width = 0.2

        for i, (component, color) in enumerate(zip(components, colors)):
            plt.bar(indices + i * bar_width, top_events[component],
                    width=bar_width, label=component.replace('_score', ''), color=color)

        plt.xlabel('Events (ranked by combined score)')
        plt.ylabel('Component Scores')
        plt.title('Score Components for Top Events')
        plt.xticks(indices + bar_width * 1.5, [f"E{i + 1}" for i in range(len(top_events))])
        plt.legend()
        plt.tight_layout()

        # Create Results directory if it doesn't exist
        if not os.path.exists('Results'):
            os.makedirs('Results')

        plt.savefig('Results/top_events_scores.png')
        print(f"Saved top events visualization to 'Results/top_events_scores.png'")

        # Create a scatter plot of social vs. interest scores for utility analysis
        plt.figure(figsize=(10, 8))
        plt.scatter(events_with_scores['social_score'], events_with_scores['interest_score'],
                    c=events_with_scores['combined_score'], cmap='viridis', alpha=0.7)
        plt.colorbar(label='Combined Score')
        plt.xlabel('Social Score')
        plt.ylabel('Interest Score')
        plt.title('Utility Analysis: Social vs. Interest Scores')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('Results/utility_scatter.png')
        print(f"Saved utility analysis visualization to 'Results/utility_scatter.png'")
    else:
        # Close any figures without saving if visualizations are disabled
        plt.close('all')

    # Print top events details
    top_events = events_with_scores.head(min(top_n, len(events_with_scores)))
    print(f"\nTop {len(top_events)} events by combined score:")
    for i, (_, event) in enumerate(top_events.iterrows(), 1):
        event_id = event['event_id']
        combined = event['combined_score']

        # Extract basic event info
        event_time = event['start_time']
        city = event['city'] if pd.notna(event['city']) else "Unknown"
        country = event['country'] if pd.notna(event['country']) else "Unknown"

        # Get component scores
        social = event.get('social_score', 0.0)
        interest = event.get('interest_score', 0.0)
        temporal = event.get('temporal_score', 0.0)
        demographic = event.get('demographic_score', 0.0)

        # Print event details
        print(f"{i}. Event {event_id} ({city}, {country}, {event_time})")
        print(f"   Combined Score: {combined:.4f}")
        print(f"   Components: social={social:.4f}, interest={interest:.4f}, "
              f"temporal={temporal:.4f}, demographic={demographic:.4f}")

    return events_with_scores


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
    plt.savefig('Results/social_score_distribution.png')
    print(f"\nSaved social score distribution histogram to 'Results/social_score_distribution.png'")

    return events_with_scores

def normalize_social_scores(social_scores):
    """
    Normalize social scores using log transformation followed by min-max normalization.
    This handles the tiny magnitude of Katz scores effectively.
    """
    if not social_scores or len(social_scores) == 0:
        return {}

    # Filter out zero scores for log transformation
    non_zero_scores = {k: v for k, v in social_scores.items() if v > 0}

    if not non_zero_scores:
        # If all scores are zero, return uniform scores
        return {event_id: 0.0 for event_id in social_scores}

    # Apply log transformation
    log_scores = {event_id: np.log(score) for event_id, score in non_zero_scores.items()}

    # Get min and max of log scores
    log_values = list(log_scores.values())
    min_log = min(log_values)
    max_log = max(log_values)

    # Handle case where all log scores are identical
    if max_log == min_log:
        normalized = {event_id: 0.5 for event_id in social_scores}
    else:
        # Normalize log scores to [0, 1]
        normalized = {}
        for event_id in social_scores:
            if event_id in log_scores:
                normalized[event_id] = (log_scores[event_id] - min_log) / (max_log - min_log)
            else:
                # Assign 0 to original zero scores
                normalized[event_id] = 0.0

    return normalized

def recommend_events(user_id, users_file, events_file, graph_file, event_attendees_file, train_file,
                     yes_weight=1.0, maybe_weight=0.3, top_n=10, geo_filter=True, city_match_only=False,
                     algorithm="katz", w_social=0.4, w_interest=0.3, w_temporal=0.2, w_demographic=0.1,
                     save_visualizations=True, **algorithm_params):
    """
    End-to-end event recommendation process using combined multi-component scoring.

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
    train_file : str
        Path to training data file with user interests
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
    w_social : float, optional
        Weight for social component in final ranking (default: 0.4)
    w_interest : float, optional
        Weight for interest component in final ranking (default: 0.3)
    w_temporal : float, optional
        Weight for temporal component in final ranking (default: 0.2)
    w_demographic : float, optional
        Weight for demographic component in final ranking (default: 0.1)
    **algorithm_params : dict
        Additional parameters for the link prediction algorithm

    Returns:
    --------
    pandas.DataFrame
        DataFrame of recommended events with combined scores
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
        return pd.DataFrame(), {}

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
        return pd.DataFrame(), {}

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
            return pd.DataFrame(), {}
    else:
        print(f"Graph file {graph_file} not found. Please run user_graph_builder.py first.")
        return pd.DataFrame(), {}

    # Step 3: Extract attendee information for filtered events
    print("\nStep 3: Extracting attendee information for filtered events")
    event_attendees = extract_attendee_lists(event_attendees_file, filtered_events)

    if not event_attendees:
        print("No attendee information found for filtered events. Cannot calculate social scores.")
        return filtered_events, {}

    # Step 4: Set up algorithm parameters for link prediction with user-specific optimization
    print(f"\nStep 4: Setting up link prediction with {algorithm} algorithm and local optimization")
    
    # Ensure we're using local optimization for each user
    algorithm_params['local'] = True
    algorithm_params['user_id'] = user_id
    
    # Set improved default parameters if not explicitly provided
    if 'max_depth' not in algorithm_params:
        algorithm_params['max_depth'] = 4  # Increased from default 3
    
    if 'threshold' not in algorithm_params:
        algorithm_params['threshold'] = 1e-6  # Reduced from default 1e-4/1e-5
        
    if 'beta' not in algorithm_params:
        # Will be optimized by the local neighborhood sampler instead of setting a fixed value
        print("Beta parameter will be dynamically optimized based on user's local network")

    # Create predictor for parameter optimization
    try:
        predictor = get_link_predictor(algorithm, **algorithm_params)
        
        # Optimize parameters using local neighborhood sampling
        print("Using local neighborhood-based parameter optimization")
        print(f"Initial parameters: max_depth={algorithm_params.get('max_depth')}, " +
              f"threshold={algorithm_params.get('threshold')}, local={algorithm_params.get('local')}")
        
        # Run local optimization with enhanced parameters
        optimized_params = predictor.optimize_katz_locally(
            user_graph, 
            user_id, 
            initial_radius=3,  # Start with larger radius for better sampling
            min_nodes=1500,    # Ensure sufficient nodes for accurate eigenvalue estimation
            max_radius=5,      # Allow larger radius if needed
            verbose=True
        )
        
        # If local optimization fails, try with adjusted parameters
        if 'fallback' in optimized_params and optimized_params['fallback']:
            print("Local optimization resulted in fallback parameters. Retrying with adjusted values.")
            # Try again with more aggressive parameters
            optimized_params = predictor.optimize_katz_locally(
                user_graph,
                user_id,
                initial_radius=2,    # Start smaller but search more thoroughly
                min_nodes=1000,      # Accept smaller but more focused subgraph
                max_radius=4,        # Still allow some expansion
                verbose=True
            )
            
        # Update algorithm parameters with optimized values
        algorithm_params.update(optimized_params)
        print(f"Using locally optimized parameters: {optimized_params}")
        
    except ValueError as e:
        print(f"Error with link prediction algorithm: {e}")
        print(f"Falling back to preset parameter values")
        
        # Use moderate preset values that work well for most cases
        algorithm_params.update({
            'beta': 0.015,           # Stronger path contribution
            'max_depth': 4,          # Increased depth
            'threshold': 1e-6,       # Reduced pruning
            'local': True,           # Still enable local optimization
            'fallback': True         # Mark these as fallback parameters
        })

    # Step 5: Compute social scores using the user-specific optimized parameters
    print(f"\nStep 5: Computing social scores for filtered events using optimized {algorithm}")
    social_scores, social_details = compute_social_scores_for_events(
        user_graph,
        user_id,
        event_attendees,
        algorithm=algorithm,
        yes_weight=yes_weight,
        maybe_weight=maybe_weight,
        **algorithm_params  # All optimized parameters are passed here
    )
    
    # Check if we reached any target nodes - if not, make one more attempt with aggressive parameters
    non_zero_scores = sum(1 for score in social_scores.values() if score > 0)
    if non_zero_scores == 0:
        print("\nWARNING: No target nodes were reached despite optimization. Making one final attempt.")
        
        # Create a new predictor with very aggressive parameters for maximum reach
        final_attempt_params = {
            "beta": 0.02,          # Very strong path contribution (close to stability limit)
            "max_depth": 5,        # Maximum reasonable depth
            "threshold": 1e-8,     # Minimal pruning
            "user_id": user_id,    # Still use user-specific context
            "local": True          # Still enable local optimization
        }
        
        print(f"Final attempt parameters: beta={final_attempt_params['beta']}, " +
              f"max_depth={final_attempt_params['max_depth']}, " +
              f"threshold={final_attempt_params['threshold']}")
              
        # Use the aggressive parameters for a final attempt
        social_scores, social_details = compute_social_scores_for_events(
            user_graph,
            user_id,
            event_attendees,
            algorithm=algorithm,
            yes_weight=yes_weight,
            maybe_weight=maybe_weight,
            **final_attempt_params
        )
        
        # Check if final attempt succeeded
        non_zero_scores = sum(1 for score in social_scores.values() if score > 0)
        print(f"Final attempt reached {non_zero_scores} target nodes")
        
        # Update algorithm_params for later use if successful
        if non_zero_scores > 0:
            algorithm_params.update(final_attempt_params)

    # Normalize social scores before combining
    normalized_social_scores = normalize_social_scores(social_scores)

    # Step 6: Compute interest scores
    print("\nStep 6: Computing interest scores")
    interest_scores = compute_interest_scores_for_events(
        user_id, filtered_events, train_file, events_file
    )

    # Step 7: Compute temporal compatibility scores
    print("\nStep 7: Computing temporal compatibility scores")
    temporal_scores = compute_temporal_scores_for_events(
        user_id, filtered_events, train_file, events_file
    )

    # Step 8: Compute demographic scores
    print("\nStep 8: Computing demographic scores")
    demographic_scores = compute_demographic_scores_for_events(
        user_id, filtered_events, users_file, event_attendees
    )

    # Step 9: Combine scores and generate final ranking
    print("\nStep 9: Combining scores and generating final ranking")
    combined_scores, score_details = combine_scores(
        normalized_social_scores, interest_scores, temporal_scores, demographic_scores,
        w_social=w_social, w_interest=w_interest, 
        w_temporal=w_temporal, w_demographic=w_demographic
    )

    # Step 10: Analyze results and return recommendations
    print("\nStep 10: Analyzing combined scores and generating recommendations")
    recommendations = analyze_combined_scores(
        combined_scores,
        score_details,
        filtered_events,
        top_n=top_n,
        save_visualizations=save_visualizations
    )

    total_time = time.time() - total_start_time
    print(f"\nRecommendation process completed in {total_time:.2f} seconds")

    return recommendations, score_details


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
    base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
    users_file = f"{base_path}users.csv"
    events_file = f"{base_path}events.csv"
    graph_file = f"{base_path}user_graph.gpickle"
    event_attendees_file = f"{base_path}event_attendees.csv"
    train_file = f"{base_path}train.csv"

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
    recommendations, score_details = recommend_events(
        user_id,
        users_file,
        events_file,
        graph_file,
        event_attendees_file,
        train_file,
        yes_weight=1.0,          # Weight for confirmed attendees
        maybe_weight=0.3,        # Weight for maybe attendees
        top_n=10,                # Show top 10 recommendations
        geo_filter=True,         # Apply geographic filtering
        city_match_only=False,   # Don't restrict to exact city match
        algorithm="katz",        # Use Katz algorithm
        w_social=0.4,            # Weight for social score component
        w_interest=0.3,          # Weight for interest score component
        w_temporal=0.2,          # Weight for temporal score component
        w_demographic=0.1,       # Weight for demographic score component
        max_depth=3,             # Maximum path length for Katz
        threshold=1e-5           # Minimum contribution threshold for Katz
    )