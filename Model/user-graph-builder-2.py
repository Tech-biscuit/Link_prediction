import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def build_user_user_graph(members_file, edges_file):
    """
    Build an undirected, weighted user-user graph using NetworkX.
    
    Parameters:
    -----------
    members_file : str
        Path to the metamembers.csv file containing user data
    edges_file : str
        Path to the member_edges_sampled.csv file containing edge data
        
    Returns:
    --------
    networkx.Graph
        An undirected, weighted graph representing user connections
    """
    # Step 1: Initialize a NetworkX Graph
    G = nx.Graph()
    
    # Step 2: Load user data from meta_members.csv
    try:
        members_df = pd.read_csv(members_file)
        print(f"Loaded {len(members_df)} user records from {members_file}")
    except Exception as e:
        print(f"Error loading members file: {e}")
        return G
    
    # Step 3: Add nodes to the graph with attributes
    for _, row in members_df.iterrows():
        member_id = row['member_id']
        
        # Create a dictionary of attributes for this node
        attributes = {
            'name': row['name'] if pd.notna(row['name']) else '',
            'hometown': row['hometown'] if pd.notna(row['hometown']) else '',
            'city': row['city'] if pd.notna(row['city']) else '',
            'state': row['state'] if pd.notna(row['state']) else '',
            'lat': row['lat'] if pd.notna(row['lat']) else None,
            'lon': row['lon'] if pd.notna(row['lon']) else None
        }
        
        # Add the node with its attributes
        G.add_node(member_id, **attributes)
    
    # Step 4: Load edge data from member_edges_sampled.csv
    try:
        edges_df = pd.read_csv(edges_file)
        print(f"Loaded {len(edges_df)} edge records from {edges_file}")
    except Exception as e:
        print(f"Error loading edges file: {e}")
        return G
    
    # Step 5: Add edges to the graph with weights
    for _, row in edges_df.iterrows():
        member1 = row['member1']
        member2 = row['member2']
        weight = row['weight']
        
        # Optional: Add nodes if they don't exist (in case of data mismatch)
        if member1 not in G:
            G.add_node(member1)
        if member2 not in G:
            G.add_node(member2)
        
        # Add the edge with its weight
        G.add_edge(member1, member2, weight=weight)
    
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
        print(f"\nSample edge {sample_edge} attributes:")
        for key, value in G.edges[sample_edge].items():
            print(f"  {key}: {value}")
    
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
                      f"({len(largest_cc)/G.number_of_nodes()*100:.2f}% of all nodes)")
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
        
        # Calculate weighted degree statistics
        try:
            weighted_degrees = [d for _, d in G.degree(weight='weight')]
            avg_weighted_degree = sum(weighted_degrees) / len(weighted_degrees) if weighted_degrees else 0
            print(f"  Average weighted degree: {avg_weighted_degree:.2f}")
            print(f"  Maximum weighted degree: {max(weighted_degrees) if weighted_degrees else 0}")
        except Exception as e:
            print(f"  Error calculating weighted degree statistics: {e}")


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
        # Get this hub's neighbors, sorted by their degree
        hub_neighbors = list(G.neighbors(hub))
        if not hub_neighbors:
            continue

        # Sort neighbors by weight of connection to this hub
        weighted_neighbors = [(n, G[hub][n].get('weight', 1)) for n in hub_neighbors
                              if n not in sample_nodes]
        weighted_neighbors.sort(key=lambda x: x[1], reverse=True)

        # Add top neighbors
        for neighbor, _ in weighted_neighbors[:neighbors_per_hub]:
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

    # Get edge weights for edge thickness
    edge_weights = [G_sample[u][v].get('weight', 1) for u, v in G_sample.edges()]

    # Normalize weights for better visualization
    if edge_weights:
        max_weight = max(edge_weights)
        edge_widths = [0.5 + 2.0 * w / max_weight for w in edge_weights]
    else:
        edge_widths = [1.0]

    # Draw the graph
    print("Drawing graph...")

    # Draw edges with transparency based on weight
    # Fixed: Correct unpacking of edge tuples
    for (u, v), w in zip(G_sample.edges(), edge_widths):
        nx.draw_networkx_edges(
            G_sample, pos,
            edgelist=[(u, v)],
            width=w,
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
    Save the graph to a file.
    
    Parameters:
    -----------
    G : networkx.Graph
        The user-user graph to save
    output_file : str
        Path to save the graph
    """
    try:
        # Determine file format based on extension
        _, ext = os.path.splitext(output_file)
        
        if ext.lower() == '.gexf':
            nx.write_gexf(G, output_file)
        elif ext.lower() == '.graphml':
            nx.write_graphml(G, output_file)
        elif ext.lower() == '.gml':
            nx.write_gml(G, output_file)
        elif ext.lower() == '.edgelist':
            nx.write_edgelist(G, output_file)
        else:
            # Default to GEXF if extension not recognized
            nx.write_gexf(G, output_file)
        
        print(f"Graph saved to {output_file}")
    except Exception as e:
        print(f"Error saving graph: {e}")

def main():
    """
    Main function to build and analyze the user-user graph.
    """
    # File paths
    members_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/meta_members.csv'
    edges_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/member_edges.csv'
    
    # Build the graph
    print("Building user-user graph...")
    user_graph = build_user_user_graph(members_file, edges_file)
    
    # Analyze the graph
    print("\nAnalyzing the graph...")
    analyze_graph(user_graph)
    
    # Visualize a sample of the graph
    visualize_dense_subgraph(user_graph, output_file='user_graph.png', sample_size=100)
    
    print("\nGraph building and analysis complete!")
    
    return user_graph

if __name__ == "__main__":
    import os
    main()
