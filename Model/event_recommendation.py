import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import time
from collections import defaultdict
import heapq
import os

# Import our modules
from user_graph_builder_2 import build_user_user_graph
from candidate_events_generator import generate_candidate_events
from katz_approximation import compute_katz_scores_bfs, compute_social_scores_for_events
from distance_utils import compute_proximity_score, compute_event_proximity_scores

def compute_combined_utility(social_scores, proximity_scores, alpha_social=0.6, alpha_proximity=0.4):
    """
    Compute the combined utility score by weighting social and proximity scores.
    
    Parameters:
    -----------
    social_scores : dict
        Dictionary mapping event IDs to social scores
    proximity_scores : dict
        Dictionary mapping event IDs to proximity scores
    alpha_social : float, optional
        Weight for social scores (default: 0.6)
    alpha_proximity : float, optional
        Weight for proximity scores (default: 0.4)
        
    Returns:
    --------
    dict
        Dictionary mapping event IDs to their combined utility scores
    """
    # Normalize social scores to [0, 1] range
    if social_scores:
        max_social = max(social_scores.values())
        if max_social > 0:
            normalized_social = {e_id: score/max_social for e_id, score in social_scores.items()}
        else:
            normalized_social = social_scores
    else:
        normalized_social = {}
    
    # Combine scores for all events that have both social and proximity scores
    utility_scores = {}
    
    # Identify all unique event IDs across both dictionaries
    all_event_ids = set(social_scores.keys()) | set(proximity_scores.keys())
    
    for event_id in all_event_ids:
        # Get scores, defaulting to 0 if not present
        social_score = normalized_social.get(event_id, 0.0)
        proximity_score = proximity_scores.get(event_id, 0.0)
        
        # Compute weighted sum
        utility = alpha_social * social_score + alpha_proximity * proximity_score
        utility_scores[event_id] = utility
    
    return utility_scores

def analyze_utility_scores(utility_scores, candidate_events, social_scores, proximity_scores, top_n=10):
    """
    Analyze and display the utility scores for candidate events.
    
    Parameters:
    -----------
    utility_scores : dict
        Dictionary mapping event IDs to utility scores
    candidate_events : pandas.DataFrame
        DataFrame containing candidate events data
    social_scores : dict
        Dictionary mapping event IDs to social scores
    proximity_scores : dict
        Dictionary mapping event IDs to proximity scores
    top_n : int, optional
        Number of top events to display
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame containing the top event recommendations with all relevant scores
    """
    if not utility_scores:
        print("No utility scores to analyze")
        return pd.DataFrame()
    
    # Create a DataFrame for analysis
    scores_df = pd.DataFrame(
        {
            'event_id': list(utility_scores.keys()),
            'utility': list(utility_scores.values()),
            'social': [social_scores.get(e, 0.0) for e in utility_scores.keys()],
            'proximity': [proximity_scores.get(e, 0.0) for e in utility_scores.keys()]
        }
    )
    
    # Normalize social scores for better comparison
    if scores_df['social'].max() > 0:
        scores_df['social_norm'] = scores_df['social'] / scores_df['social'].max()
    else:
        scores_df['social_norm'] = 0.0
    
    # Sort by utility score
    scores_df = scores_df.sort_values(by='utility', ascending=False)
    
    # Display score statistics
    print(f"\nUtility score analysis for {len(utility_scores)} events:")
    print(f"Utility score statistics:")
    print(f"  Min: {scores_df['utility'].min():.4f}")
    print(f"  Max: {scores_df['utility'].max():.4f}")
    print(f"  Mean: {scores_df['utility'].mean():.4f}")
    print(f"  Median: {scores_df['utility'].median():.4f}")
    
    # Display top events
    top_events = scores_df.head(top_n)
    print(f"\nTop {len(top_events)} events by combined utility score:")
    
    # Merge with event details
    if not candidate_events.empty:
        candidate_events['event_id'] = candidate_events['event_id'].astype(str)
        top_events_with_details = pd.merge(
            top_events,
            candidate_events,
            on='event_id',
            how='left'
        )
    else:
        top_events_with_details = top_events
    
    # Format and display results
    result_df = pd.DataFrame()
    
    for i, row in top_events_with_details.iterrows():
        event_id = row['event_id']
        utility = row['utility']
        social = row['social']
        social_norm = row['social_norm']
        proximity = row['proximity']
        
        # Extract event details if available
        event_name = row.get('name', 'Unknown Event')
        group_name = row.get('group_name', 'Unknown Group')
        time = row.get('time', 'Unknown Time')
        
        print(f"{i+1}. {event_name} ({group_name})")
        print(f"   Event ID: {event_id}")
        print(f"   Time: {time}")
        print(f"   Utility Score: {utility:.4f}")
        print(f"   Social Score: {social:.4f} (normalized: {social_norm:.4f})")
        print(f"   Proximity Score: {proximity:.4f}")
        print()
        
        # Add to result DataFrame
        result_df = pd.concat([result_df, pd.DataFrame([{
            'rank': i+1,
            'event_id': event_id,
            'name': event_name,
            'group_name': group_name,
            'time': time,
            'utility': utility,
            'social': social,
            'proximity': proximity
        }])], ignore_index=True)
    
    # Create visualizations
    
    # 1. Scatter plot of social vs proximity scores
    plt.figure(figsize=(10, 6))
    plt.scatter(
        scores_df['social_norm'], 
        scores_df['proximity'],
        alpha=0.6, 
        c=scores_df['utility'], 
        cmap='viridis',
        s=50
    )
    plt.colorbar(label='Utility Score')
    plt.xlabel('Normalized Social Score')
    plt.ylabel('Proximity Score')
    plt.title('Social vs Proximity Scores with Combined Utility')
    plt.grid(alpha=0.3)
    
    # Highlight top events
    top_indices = scores_df.head(top_n).index
    plt.scatter(
        scores_df.loc[top_indices, 'social_norm'],
        scores_df.loc[top_indices, 'proximity'],
        color='red',
        s=100,
        edgecolors='black',
        label=f'Top {top_n} Recommendations'
    )
    plt.legend()
    plt.savefig('utility_scatter.png')
    print("Saved utility scatter plot to 'utility_scatter.png'")
    
    # 2. Stacked bar chart for top events
    plt.figure(figsize=(12, 8))
    indices = range(top_n)
    
    # Data for stacked bars (normalize to show proportion)
    social_data = top_events['social_norm'].head(top_n).values
    proximity_data = top_events['proximity'].head(top_n).values
    
    # Create a DataFrame for easier plotting
    plot_df = pd.DataFrame({
        'Event': range(1, top_n+1),
        'Normalized Social Score': social_data,
        'Proximity Score': proximity_data,
        'Utility': top_events['utility'].head(top_n).values
    })
    
    # Plot
    ax = plot_df.plot(
        x='Event',
        y=['Normalized Social Score', 'Proximity Score'],
        kind='bar',
        stacked=False,
        figsize=(12, 6),
        width=0.8
    )
    
    # Plot utility as a line
    ax2 = ax.twinx()
    ax2.plot(
        plot_df['Event']-1,  # Adjust for bar position
        plot_df['Utility'],
        'ko-',
        linewidth=2,
        markersize=8,
        label='Utility Score'
    )
    ax2.set_ylabel('Utility Score')
    
    # Set labels and title
    ax.set_xlabel('Top Events')
    ax.set_ylabel('Component Scores')
    ax.set_title('Component and Utility Scores for Top Events')
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('top_events_scores.png')
    print("Saved top events scores chart to 'top_events_scores.png'")
    
    return result_df

def recommend_events(user_id, alpha_social=0.6, alpha_proximity=0.4, max_events=50, 
                    beta=None, max_depth=3, threshold=1e-5, gamma=0.05,
                    base_path='/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/'):
    """
    Main function to generate event recommendations for a user.
    
    Parameters:
    -----------
    user_id : int
        ID of the user to recommend events for
    alpha_social : float, optional
        Weight for social score component (default: 0.6)
    alpha_proximity : float, optional
        Weight for proximity score component (default: 0.4)
    max_events : int, optional
        Maximum number of candidate events to consider (default: 50)
    beta : float, optional
        Damping factor for Katz score computation (default: Auto-estimated)
    max_depth : int, optional
        Maximum depth for BFS-like Katz computation (default: 3)
    threshold : float, optional
        Minimum contribution threshold for Katz (default: 1e-5)
    gamma : float, optional
        Decay rate for distance-to-proximity conversion (default: 0.05)
    base_path : str, optional
        Base path for data files
        
    Returns:
    --------
    tuple
        (recommended_events, utility_scores, candidate_events)
    """
    start_time = time.time()
    
    # 1. Load data
    print("Loading data...")
    # File paths
    members_file = f'{base_path}meta_members.csv'
    edges_file = f'{base_path}member_edges.csv'
    member_group_file = f'{base_path}member_to_group_edges.csv'
    events_file = f'{base_path}meta_events.csv'
    groups_file = f'{base_path}meta_groups.csv'
    
    # Load members data for location information
    members_df = pd.read_csv(members_file)
    
    # 2. Build user-user graph
    print("Building user-user graph...")
    user_graph = build_user_user_graph(members_file, edges_file)
    
    # 3. Generate candidate events
    print(f"Generating candidate events for user {user_id}...")
    candidate_events, event_attendees = generate_candidate_events(
        user_id, member_group_file, events_file, groups_file,
        min_weight=1, max_events=max_events
    )
    
    # 4. Compute social scores using Katz
    print("Computing social scores...")
    if beta is None:
        # Estimate beta from graph if not provided
        degrees = [d for _, d in user_graph.degree()]
        avg_degree = sum(degrees) / len(degrees) if degrees else 0
        beta = 0.9 / (avg_degree + 1)  # Simple heuristic
        print(f"Estimated beta: {beta:.6f}")
    
    social_scores, social_details = compute_social_scores_for_events(
        user_graph, user_id, event_attendees, 
        beta=beta, max_depth=max_depth, threshold=threshold
    )
    
    # 5. Compute proximity scores
    print("Computing proximity scores...")
    proximity_scores = compute_event_proximity_scores(
        user_id, candidate_events, members_df
    )
    
    # 6. Compute combined utility
    print("Computing combined utility scores...")
    utility_scores = compute_combined_utility(
        social_scores, proximity_scores,
        alpha_social=alpha_social, alpha_proximity=alpha_proximity
    )
    
    # 7. Analyze and return recommendations
    print("Generating final recommendations...")
    recommended_events = analyze_utility_scores(
        utility_scores, candidate_events, social_scores, proximity_scores
    )
    
    elapsed_time = time.time() - start_time
    print(f"\nRecommendation process completed in {elapsed_time:.2f} seconds")
    
    return recommended_events, utility_scores, candidate_events

def main():
    """
    Main function to demonstrate the event recommendation system.
    """
    # Select a user for recommendation
    user_id = 2069  # Example user
    
    # Generate recommendations with balanced weights
    recommendations, utility_scores, candidate_events = recommend_events(
        user_id,
        alpha_social=0.6,
        alpha_proximity=0.4,
        max_events=50
    )
    
    # You can adjust the weights to see how recommendations change
    print("\nRecommendation process complete!")
    print(f"Generated {len(recommendations)} recommendations for user {user_id}")
    
    return recommendations, utility_scores, candidate_events

if __name__ == "__main__":
    main()
