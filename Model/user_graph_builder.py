import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import pickle  # Add pickle import


def build_user_user_graph(users_file, user_friends_file):
    """
    Build an undirected user-user graph using NetworkX.

    Parameters:
    -----------
    users_file : str
        Path to the users.csv file containing user data
    user_friends_file : str
        Path to the user_friends.csv file containing friendship data

    Returns:
    --------
    networkx.Graph
        An undirected graph representing user connections
    """
    # Step 1: Initialize a NetworkX Graph
    G = nx.Graph()

    # Step 2: Load user data from users.csv
    try:
        users_df = pd.read_csv(users_file)
        print(f"Loaded {len(users_df)} user records from {users_file}")
    except Exception as e:
        print(f"Error loading users file: {e}")
        return G

    # Step 3: Add nodes to the graph with attributes
    for _, row in tqdm(users_df.iterrows(), total=len(users_df), desc="Adding nodes"):
        user_id = row['user_id']

        # Create a dictionary of attributes for this node
        # FIXED: Convert None to empty string or 0 for timezone
        attributes = {
            'locale': row['locale'] if pd.notna(row.get('locale')) else '',
            'birthyear': row['birthyear'] if pd.notna(row.get('birthyear')) else '',
            'gender': row['gender'] if pd.notna(row.get('gender')) else '',
            'joinedAt': row['joinedAt'] if pd.notna(row.get('joinedAt')) else '',
            'location': row['location'] if pd.notna(row.get('location')) else '',
            'timezone': row['timezone'] if pd.notna(row.get('timezone')) else 0  # Use 0 instead of None
        }

        # Add the node with its attributes
        G.add_node(user_id, **attributes)

    # Step 4: Load friendship data from user_friends.csv
    try:
        user_friends_df = pd.read_csv(user_friends_file)
        print(f"Loaded {len(user_friends_df)} friendship records from {user_friends_file}")
    except Exception as e:
        print(f"Error loading user friends file: {e}")
        return G

    # Step 5: Add edges to the graph based on friendships
    for _, row in tqdm(user_friends_df.iterrows(), total=len(user_friends_df), desc="Adding edges"):
        user = row['user']

        # Skip if no friends (empty cell or NaN)
        if pd.isna(row.get('friends')) or row['friends'].strip() == '':
            continue

        # Parse the space-delimited list of friend IDs
        try:
            friends = list(map(int, row['friends'].split()))
        except Exception as e:
            print(f"Error parsing friends for user {user}: {e}")
            continue

        # Add edges for each friendship
        for friend in friends:
            # Skip if trying to add edge to self
            if user == friend:
                continue

            # Add nodes if they don't exist (in case of data mismatch)
            if user not in G:
                G.add_node(user)
            if friend not in G:
                G.add_node(friend)

            # Simply add the edge - no need to check for duplicates or add weights
            G.add_edge(user, friend)

    # Step 6: Clean up the graph
    # Remove self-loops
    self_loops = list(nx.selfloop_edges(G))
    G.remove_edges_from(self_loops)
    print(f"Removed {len(self_loops)} self-loops from the graph")

    return G


def analyze_graph(G):
    """
    Perform basic analysis on the graph to ensure it was created correctly.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph to analyze
    """
    print(f"\nGraph Information:")
    print(f"Number of nodes: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")

    if G.number_of_nodes() > 0:
        # Print information about a sample node
        sample_node = list(G.nodes())[0]
        print(f"\nSample node (ID: {sample_node}) attributes:")
        for key, value in G.nodes[sample_node].items():
            print(f"  {key}: {value}")

    if G.number_of_edges() > 0:
        # Print information about a sample edge
        sample_edge = list(G.edges())[0]
        print(f"\nSample edge {sample_edge}")

    # Calculate basic graph metrics
    if G.number_of_nodes() > 0:
        print("\nGraph metrics:")

        # Graph connectivity
        try:
            is_connected = nx.is_connected(G)
            print(f"  Is connected: {is_connected}")

            # Get the largest connected component if the graph is not connected
            if not is_connected:
                largest_cc = max(nx.connected_components(G), key=len)
                print(f"  Largest connected component size: {len(largest_cc)} nodes "
                      f"({len(largest_cc) / G.number_of_nodes() * 100:.2f}% of all nodes)")
        except Exception as e:
            print(f"  Error calculating connectivity: {e}")

        # Calculate degree statistics
        try:
            degrees = [d for _, d in G.degree()]
            avg_degree = sum(degrees) / len(degrees) if degrees else 0
            print(f"  Average degree: {avg_degree:.2f}")
            print(f"  Maximum degree: {max(degrees) if degrees else 0}")
        except Exception as e:
            print(f"  Error calculating degree statistics: {e}")

        # Calculate additional metrics
        try:
            # Sample a subset of nodes for clustering coefficient calculation (for performance)
            if G.number_of_nodes() > 1000:
                sample_size = min(1000, G.number_of_nodes())
                sampled_nodes = list(G.nodes())[:sample_size]
                clustering_coef = nx.clustering(G.subgraph(sampled_nodes))
                avg_clustering = sum(clustering_coef.values()) / len(clustering_coef)
                print(f"  Average clustering coefficient (sampled): {avg_clustering:.4f}")
            else:
                avg_clustering = nx.average_clustering(G)
                print(f"  Average clustering coefficient: {avg_clustering:.4f}")
        except Exception as e:
            print(f"  Error calculating clustering coefficient: {e}")


def visualize_dense_subgraph(G, output_file=None, sample_size=1000):
    """
    Visualize a dense subgraph focused on the most connected nodes.
    This function specifically targets hub nodes and their connections
    to better represent the true density of the graph.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph to visualize
    output_file : str, optional
        If provided, save the visualization to this file
    sample_size : int, optional
        Number of nodes to include in the visualization
    """
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np

    if G.number_of_nodes() == 0:
        print("Cannot visualize empty graph")
        return

    plt.figure(figsize=(12, 10))

    # Get the top hub nodes sorted by degree
    print("Finding hub nodes...")
    degrees = dict(G.degree())
    sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)

    # Select top hub nodes to serve as centers of our visualization
    num_hubs = min(20, sample_size // 5)  # Use up to 20 hubs or 1/5 of sample size
    hub_nodes = [node for node, degree in sorted_nodes[:num_hubs]]

    # For each hub, add some of its neighbors
    sample_nodes = set(hub_nodes)
    neighbors_per_hub = min(15, (sample_size - len(hub_nodes)) // len(hub_nodes))

    print(f"Selected {len(hub_nodes)} hub nodes with avg degree {np.mean([degrees[n] for n in hub_nodes]):.1f}")
    print(f"Adding up to {neighbors_per_hub} neighbors per hub")

    for hub in hub_nodes:
        # Get this hub's neighbors
        hub_neighbors = list(G.neighbors(hub))
        if not hub_neighbors:
            continue

        # Add neighbors that aren't already in the sample
        new_neighbors = [n for n in hub_neighbors if n not in sample_nodes]

        # Add up to neighbors_per_hub neighbors
        for neighbor in new_neighbors[:neighbors_per_hub]:
            sample_nodes.add(neighbor)
            if len(sample_nodes) >= sample_size:
                break

        if len(sample_nodes) >= sample_size:
            break

    # If we still need more nodes, add some from the largest component
    if len(sample_nodes) < sample_size:
        components = list(nx.connected_components(G))
        if components:
            largest_cc = max(components, key=len)
            additional_nodes = [n for n in largest_cc if n not in sample_nodes]
            sample_nodes.update(additional_nodes[:sample_size - len(sample_nodes)])

    # Create the subgraph
    sample_nodes = list(sample_nodes)[:sample_size]
    G_sample = G.subgraph(sample_nodes)

    # Print information about the sample
    print(f"Visualizing subgraph with {G_sample.number_of_nodes()} nodes and {G_sample.number_of_edges()} edges")
    print(f"Density in sample: {nx.density(G_sample):.4f}")

    # Use a specialized layout for better visualization
    print("Computing graph layout...")
    pos = nx.kamada_kawai_layout(G_sample)  # This often gives better layouts for dense graphs

    # Calculate node sizes based on degree
    node_sizes = [20 + 5 * degrees[n] ** 0.5 for n in G_sample.nodes()]

    # Draw the graph with uniform edge thickness
    print("Drawing graph...")

    # Draw edges with uniform thickness
    nx.draw_networkx_edges(
        G_sample, pos,
        width=1.0,
        alpha=0.6,
        edge_color='gray'
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G_sample, pos,
        node_size=node_sizes,
        node_color='blue',
        alpha=0.8
    )

    # Add labels for the hub nodes only
    hub_labels = {node: str(node) for node in hub_nodes if node in G_sample}
    nx.draw_networkx_labels(
        G_sample, pos,
        labels=hub_labels,
        font_size=8,
        font_color='white'
    )

    plt.title(
        f"User-User Graph - Dense Subgraph\n({G.number_of_nodes()} total nodes, {G.number_of_edges()} total edges)")
    plt.axis('off')

    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_file}")
    else:
        plt.show()

    return G_sample  # Return the sample graph for potential further analysis


def save_graph(G, output_file):
    """
    Save the graph to a file using pickle format.

    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph to save
    output_file : str
        Path to save the graph
    """
    try:
        # FIXED: Use pickle instead of other formats for compatibility with social_event_ranker.py
        import pickle
        with open(output_file, 'wb') as f:
            pickle.dump(G, f)
        print(f"Graph saved to {output_file}")
    except Exception as e:
        print(f"Error saving graph: {e}")


def main():
    """
    Main function to build and analyze the user-user graph.
    """
    # File paths - adjust as needed for your environment
    users_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/users.csv'
    user_friends_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/user_friends.csv'

    # Set the output file path to match exactly what social_event_ranker.py expects
    output_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/user_graph.gpickle'

    # Build the graph
    print("Building user-user graph...")
    user_graph = build_user_user_graph(users_file, user_friends_file)

    # Analyze the graph
    print("\nAnalyzing the graph...")
    analyze_graph(user_graph)

    # Visualize a sample of the graph
    visualize_dense_subgraph(user_graph, output_file='../../../Downloads/user_graph.png', sample_size=200)

    # Save the graph for later use - FIXED: save to the correct path with pickle format
    save_graph(user_graph, output_file)

    print("\nGraph building and analysis complete!")

    return user_graph


if __name__ == "__main__":
    main()