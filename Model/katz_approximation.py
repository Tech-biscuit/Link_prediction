import networkx as nx
import pandas as pd
import numpy as np
from collections import defaultdict
import time
import matplotlib.pyplot as plt
import heapq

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
                    
                # Get edge weight
                edge_weight = G[node][neighbor].get('weight', 1.0)
                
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

def compute_social_scores_for_events(G, user_id, event_attendees, beta=0.005, max_depth=3, threshold=1e-4):
    """
    Compute social scores for events based on Katz scores from a user to event attendees.
    
    Parameters:
    -----------
    G : networkx.Graph
        The weighted user-user graph
    user_id : int
        The ID of the user for whom we're computing event scores
    event_attendees : dict
        A dictionary mapping event IDs to sets of attendee IDs
    beta : float, optional
        Damping factor for Katz computation
    max_depth : int, optional
        Maximum depth for Katz computation
    threshold : float, optional
        Threshold for Katz computation
        
    Returns:
    --------
    dict
        A dictionary mapping event IDs to their social scores
    dict
        A dictionary of details with Katz scores for each (event, attendee) pair
    """
    # Extract all unique attendees from all events
    all_attendees = set()
    for attendees in event_attendees.values():
        all_attendees.update(attendees)
    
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
    
    # For each event, compute the social score as the sum of Katz scores of its attendees
    social_scores = {}
    details = {}
    
    for event_id, attendees in event_attendees.items():
        # Skip if the user is the only attendee
        if len(attendees) <= 1 and user_id in attendees:
            social_scores[event_id] = 0.0
            details[event_id] = {}
            continue
        
        # Get Katz scores for each attendee (excluding the user themselves)
        attendee_scores = {
            attendee: katz_scores.get(attendee, 0.0) 
            for attendee in attendees if attendee != user_id
        }
        
        # Compute social score as sum of all Katz scores for this event's attendees
        event_social_score = sum(attendee_scores.values())
        social_scores[event_id] = event_social_score
        details[event_id] = attendee_scores
    
    return social_scores, details

def analyze_social_scores(social_scores, details, event_data=None, top_n=5):
    """
    Analyze the social scores for events.
    
    Parameters:
    -----------
    social_scores : dict
        A dictionary mapping event IDs to their social scores
    details : dict
        A dictionary with detailed Katz scores for each (event, attendee) pair
    event_data : pd.DataFrame, optional
        DataFrame containing event information
    top_n : int, optional
        Number of top events to show in the analysis
        
    Returns:
    --------
    None
    """
    if not social_scores:
        print("No social scores to analyze")
        return
    
    print(f"\nSocial score analysis for {len(social_scores)} events:")
    
    # Basic statistics
    scores = list(social_scores.values())
    print(f"Score statistics:")
    print(f"  Min: {min(scores):.6f}")
    print(f"  Max: {max(scores):.6f}")
    print(f"  Mean: {np.mean(scores):.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    
    # Top events by social score
    top_events = heapq.nlargest(top_n, social_scores.items(), key=lambda x: x[1])
    print(f"\nTop {len(top_events)} events by social score:")
    
    for i, (event_id, score) in enumerate(top_events, 1):
        event_info = ""
        if event_data is not None and not event_data.empty:
            event_row = event_data[event_data['event_id'].astype(str) == str(event_id)]
            if not event_row.empty:
                # Extract name and group if available
                event_name = event_row.iloc[0].get('name', 'Unknown')
                group_name = event_row.iloc[0].get('group_name', 'Unknown Group')
                event_info = f"{event_name} ({group_name})"
        
        # Get attendee details for this event
        attendee_count = len(details.get(event_id, {}))
        
        # Print event details
        print(f"{i}. Event {event_id}: {event_info}")
        print(f"   Social Score: {score:.6f}")
        print(f"   Attendees: {attendee_count}")
        
        # Show top contributors for this event
        if event_id in details and details[event_id]:
            top_contributors = heapq.nlargest(3, details[event_id].items(), key=lambda x: x[1])
            print(f"   Top contributing attendees:")
            for attendee, katz_score in top_contributors:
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
    print(f"Estimating optimal beta parameter...")
    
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
    
    # For large graphs, estimate using a sample
    print(f"Estimating using a sample of {sample_size} nodes...")
    
    # Sample nodes, biased toward high-degree nodes
    degrees = dict(G.degree())
    nodes = list(G.nodes())
    
    # Probability proportional to degree
    if sum(degrees.values()) > 0:
        probs = [degrees[n] / sum(degrees.values()) for n in nodes]
        sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), 
                                       p=probs, replace=False)
    else:
        sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), 
                                       replace=False)
    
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

def main():
    """
    Main function to demonstrate the Katz approximation.
    """
    # File paths - adjust as needed for your environment
    base_path = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/'
    members_file = f'{base_path}meta_members.csv'
    edges_file = f'{base_path}member_edges.csv'
    member_group_file = f'{base_path}member_to_group_edges.csv'
    events_file = f'{base_path}meta_events.csv'
    groups_file = f'{base_path}meta_groups.csv'
    
    # Build the user-user graph
    print("Building user-user graph...")
    from user_graph_builder_2 import build_user_user_graph
    user_graph = build_user_user_graph(members_file, edges_file)
    
    # Select a user ID
    user_id = 2069  # Example user ID
    
    # Estimate optimal beta
    beta = estimate_optimal_beta(user_graph)
    
    # Generate candidate events for the user
    print(f"\nGenerating candidate events for user {user_id}...")
    from candidate_events_generator import generate_candidate_events
    candidate_events, event_attendees = generate_candidate_events(
        user_id, member_group_file, events_file, groups_file,
        min_weight=1, max_events=50
    )
    
    # Compute social scores for these events
    print(f"\nComputing social scores for {len(event_attendees)} events...")
    social_scores, details = compute_social_scores_for_events(
        user_graph, user_id, event_attendees, 
        beta=beta, max_depth=3, threshold=1e-5
    )
    
    # Analyze the social scores
    analyze_social_scores(social_scores, details, candidate_events)
    
    print("\nKatz-based social scoring complete!")
    
    return user_graph, candidate_events, social_scores, details

if __name__ == "__main__":
    main()
