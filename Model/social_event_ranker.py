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
import pickle  # Added for loading the graph
from datetime import datetime

# Import our module implementation
from temporal_geo_filter import filter_events_for_user, normalize_location


def compute_katz_scores_bfs(G, source_user, beta=0.005, max_depth=3, threshold=1e-4, target_users=None):
    """
    Compute approximate Katz scores from source_user to other users using a BFS-like approach.

    Parameters:
    -----------
    G : networkx.Graph
        The weighted user-user graph
    source_user : int
        The source user ID for whom we're computing influence scores
    beta : float, optional
        Damping factor (default: 0.005)
        Must be < 1/λ_max where λ_max is the largest eigenvalue of the adjacency matrix
    max_depth : int, optional
        Maximum number of hops to explore (default: 3)
    threshold : float, optional
        Minimum contribution threshold for propagation (default: 1e-4)
    target_users : set, optional
        If provided, only compute and return scores for these users

    Returns:
    --------
    dict
        A dictionary mapping user IDs to their approximate Katz scores from source_user
    """
    # Initialize score dictionary for all users
    scores = defaultdict(float)

    # Initialize the current frontier with just the source user
    current_frontier = {source_user: 1.0}

    # Initialize depth counter
    depth = 0

    print(f"Starting BFS-like Katz computation from user {source_user}")
    print(f"Parameters: beta={beta}, max_depth={max_depth}, threshold={threshold}")

    # Iterative propagation until max depth or frontier becomes empty
    while current_frontier and depth < max_depth:
        depth += 1
        print(f"Propagation step {depth}: frontier size = {len(current_frontier)}")

        # Initialize the next frontier
        next_frontier = defaultdict(float)

        # For each node in the current frontier
        for node, node_score in current_frontier.items():
            # Skip if the contribution is too small
            if node_score < threshold:
                continue

            # Get neighbors of the current node
            for neighbor in G.neighbors(node):
                # Skip self-loops
                if neighbor == source_user:
                    continue

                # Get edge weight (all 1.0 in this case since the graph is unweighted)
                edge_weight = 1.0

                # Compute contribution to the neighbor
                contribution = node_score * beta * edge_weight

                # Skip insignificant contributions
                if contribution < threshold:
                    continue

                # Add contribution to next_frontier
                next_frontier[neighbor] += contribution

                # Update the cumulative score for this neighbor
                scores[neighbor] += contribution

        # Move to the next frontier
        current_frontier = next_frontier

        # Print stats about this propagation step
        if current_frontier:
            max_val = max(current_frontier.values())
            min_val = min(current_frontier.values())
            print(f"  Propagation values: min={min_val:.6f}, max={max_val:.6f}")
            print(f"  Nodes in next frontier: {len(current_frontier)}")
        else:
            print("  Frontier is empty. Terminating propagation.")

    # If target_users is provided, filter scores to only include those users
    if target_users is not None:
        filtered_scores = {user_id: score for user_id, score in scores.items() if user_id in target_users}
        print(f"Filtered scores to {len(filtered_scores)} target users out of {len(scores)} reached users")
        return filtered_scores

    return scores


def estimate_optimal_beta(G, sample_size=1000):
    """
    Estimate an appropriate value for beta based on the graph structure.
    Beta should be < 1/λ_max where λ_max is the largest eigenvalue of the adjacency matrix.

    For large graphs, we estimate this using power iteration on a sample.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph
    sample_size : int, optional
        Number of nodes to sample for eigenvalue estimation

    Returns:
    --------
    float
        Recommended beta value
    """
    print("Estimating optimal beta parameter...")

    # For small graphs, compute the exact largest eigenvalue
    if G.number_of_nodes() <= 5000:
        try:
            print("Computing exact largest eigenvalue...")
            A = nx.adjacency_matrix(G).astype(float)
            import scipy.sparse.linalg as sla
            lambda_max = sla.eigs(A, k=1, return_eigenvectors=False)[0].real
            beta = 0.9 / lambda_max  # Set beta to 90% of the theoretical maximum
            print(f"Largest eigenvalue: {lambda_max:.4f}")
            print(f"Recommended beta: {beta:.6f}")
            return min(beta, 0.01)  # Cap at 0.01 for numerical stability
        except Exception as e:
            print(f"Error computing exact eigenvalue: {e}")
            print("Falling back to estimation...")

    # For large graphs, use a more efficient sampling method
    print(f"Estimating using a sample of {sample_size} nodes...")

    # OPTIMIZED: Sample nodes more efficiently
    nodes = list(G.nodes())

    # For very large graphs, use uniform sampling instead of degree-weighted
    # to avoid memory issues
    if G.number_of_nodes() > 1000000:
        print("Using uniform sampling due to large graph size")
        sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), replace=False)
    else:
        # Efficient degree-based sampling
        degrees = dict(G.degree())
        total_degree = sum(degrees.values())  # Calculate sum only once

        if total_degree > 0:
            # Sample with replacement and then deduplicate to handle potential duplicates
            # This is more memory efficient than creating a probability list for all nodes
            sampled = []
            while len(sampled) < min(sample_size, len(nodes)):
                # Sample one node at a time with probability proportional to degree
                idx = np.random.randint(0, len(nodes))
                node = nodes[idx]
                if np.random.random() < degrees[node] / (2 * total_degree / len(nodes)):
                    if node not in sampled:
                        sampled.append(node)
            sample_nodes = sampled
        else:
            # Fallback to uniform sampling if all degrees are zero
            sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), replace=False)

    print(f"Sampled {len(sample_nodes)} nodes")

    # Create a subgraph with the sampled nodes
    G_sample = G.subgraph(sample_nodes)

    try:
        # Compute eigenvalue for the sample
        A = nx.adjacency_matrix(G_sample).astype(float)
        import scipy.sparse.linalg as sla
        lambda_max = sla.eigs(A, k=1, return_eigenvectors=False)[0].real
        beta = 0.9 / lambda_max
        print(f"Estimated largest eigenvalue: {lambda_max:.4f}")
        print(f"Recommended beta: {beta:.6f}")
        return min(beta, 0.01)  # Cap at 0.01 for numerical stability
    except Exception as e:
        print(f"Error in eigenvalue estimation: {e}")
        print("Using default beta = 0.005")
        return 0.005  # Default fallback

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
    return event_attendees


def compute_social_scores_for_events(G, user_id, event_attendees, beta=0.005, max_depth=3, threshold=1e-4,
                                     yes_weight=1.0, maybe_weight=0.3):
    """
    Compute social scores for events based on weighted Katz scores from a user to event attendees.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph
    user_id : int
        The ID of the user for whom we're computing event scores
    event_attendees : dict
        A dictionary mapping event IDs to dictionaries with 'yes' and 'maybe' attendee sets
    beta : float, optional
        Damping factor for Katz computation
    max_depth : int, optional
        Maximum depth for Katz computation
    threshold : float, optional
        Threshold for Katz computation
    yes_weight : float, optional
        Weight for confirmed attendees (default: 1.0)
    maybe_weight : float, optional
        Weight for maybe attendees (default: 0.3)

    Returns:
    --------
    dict
        A dictionary mapping event IDs to their social scores
    dict
        A dictionary of details with Katz scores for each event
    """
    # Extract all unique attendees from all events
    all_attendees = set()
    for event_data in event_attendees.values():
        all_attendees.update(event_data['yes'])
        all_attendees.update(event_data['maybe'])

    # Remove the user themselves from the target set
    if user_id in all_attendees:
        all_attendees.remove(user_id)

    print(f"Computing Katz scores from user {user_id} to {len(all_attendees)} unique attendees")

    # Compute Katz scores only for the relevant attendees
    start_time = time.time()
    katz_scores = compute_katz_scores_bfs(
        G, user_id, beta=beta, max_depth=max_depth,
        threshold=threshold, target_users=all_attendees
    )
    elapsed_time = time.time() - start_time
    print(f"Katz computation completed in {elapsed_time:.2f} seconds")

    # For each event, compute the social score as the weighted sum of Katz scores of its attendees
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
            katz_scores.get(attendee, 0.0) for attendee in yes_attendees if attendee != user_id) * yes_weight
        maybe_score = sum(
            katz_scores.get(attendee, 0.0) for attendee in maybe_attendees if attendee != user_id) * maybe_weight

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
                [(attendee, katz_scores.get(attendee, 0.0)) for attendee in yes_attendees if attendee != user_id],
                key=lambda x: x[1]
            ) if yes_attendees else [],
            'top_maybe_contributors': heapq.nlargest(
                min(3, len(maybe_attendees)),
                [(attendee, katz_scores.get(attendee, 0.0)) for attendee in maybe_attendees if attendee != user_id],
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
        A dictionary with detailed Katz scores for each event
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
            for attendee, katz_score in top_yes:
                print(f"     User {attendee}: Katz score = {katz_score:.6f}")

        if top_maybe:
            print(f"   Top 'maybe' attendees:")
            for attendee, katz_score in top_maybe:
                print(f"     User {attendee}: Katz score = {katz_score:.6f}")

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
                     yes_weight=1.0, maybe_weight=0.3, top_n=10, geo_filter=True, city_match_only=False):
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

    # Step 1: Filter events temporally and geographically
    print(f"Step 1: Filtering events for user {user_id}")
    filtered_events = filter_events_for_user(
        user_id,
        users_file,
        events_file,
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

    # Step 4: Estimate optimal beta parameter
    print("\nStep 4: Estimating optimal beta parameter for Katz computation")
    beta = estimate_optimal_beta(user_graph)

    # Step 5: Compute social scores
    print("\nStep 5: Computing social scores for filtered events")
    social_scores, details = compute_social_scores_for_events(
        user_graph,
        user_id,
        event_attendees,
        beta=beta,
        max_depth=3,
        threshold=1e-5,
        yes_weight=yes_weight,
        maybe_weight=maybe_weight
    )

    # Step 6: Analyze results and return recommendations
    print("\nStep 6: Analyzing social scores and generating recommendations")
    recommendations = analyze_social_scores(social_scores, details, filtered_events, top_n=top_n)

    total_time = time.time() - total_start_time
    print(f"\nRecommendation process completed in {total_time:.2f} seconds")

    return recommendations, social_scores, details


def select_random_user(users_file):
    """
    Select a random user ID from the users file.

    Parameters:
    -----------
    users_file : str
        Path to the users.csv file

    Returns:
    --------
    int
        A randomly selected user ID
    """
    # Read just the user_id column to save memory
    users_df = pd.read_csv(users_file, usecols=['user_id'])

    # Select a random user ID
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

    # Select a random user or specify a user ID
    user_id = select_random_user(users_file)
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
        city_match_only=False  # Don't restrict to exact city match
    )