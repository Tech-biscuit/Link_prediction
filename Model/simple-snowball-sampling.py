import os
import random
from collections import defaultdict

def snowball_sample_user_friends(user_friends, output_file, target_size_mb=30, num_seeds=10000):
    """
    Sample user_friends.csv using snowball sampling to get a representative network sample.
    
    Parameters:
    -----------
    input_file : str
        Path to the original user_friends.csv file
    output_file : str
        Path to save the sampled file
    target_size_mb : float
        Target file size in MB
    num_seeds : int
        Number of initial seed users
    """
    print(f"Reading file: {input_file}")
    
    # Get the original file size
    original_size_mb = os.path.getsize(input_file) / (1024 * 1024)
    print(f"Original file size: {original_size_mb:.2f} MB")
    
    # Calculate the target sampling ratio
    target_ratio = target_size_mb / original_size_mb
    print(f"Target sampling ratio: {target_ratio:.4f}")
    
    # First pass: count lines and get a quick understanding of the data
    total_lines = 0
    with open(input_file, 'r') as f:
        header = f.readline().strip()
        for _ in f:
            total_lines += 1
    
    print(f"File contains {total_lines} users")
    
    # Second pass: build the network structure
    print("Building network representation...")
    user_friends = {}
    friend_counts = []
    
    with open(input_file, 'r') as f:
        # Skip header
        header = f.readline().strip()
        
        # Process each line
        for i, line in enumerate(f):
            parts = line.strip().split(',', 1)
            user_id = parts[0]
            
            if len(parts) > 1 and parts[1].strip():
                friends = parts[1].split()
                user_friends[user_id] = friends
                friend_counts.append(len(friends))
            else:
                user_friends[user_id] = []
            
            if (i + 1) % 100000 == 0:
                print(f"Processed {i + 1} users...")
    
    # Calculate average friends per user
    avg_friends = sum(friend_counts) / len(friend_counts) if friend_counts else 0
    print(f"Average friends per user: {avg_friends:.2f}")
    
    # Determine approximate target number of users
    total_users = len(user_friends)
    target_users = int(total_users * target_ratio)
    print(f"Target: ~{target_users} users from {total_users} total users")
    
    # Snowball sampling
    # 1. Select random seed users
    all_users = list(user_friends.keys())
    seed_users = set(random.sample(all_users, num_seeds))
    sampled_users = seed_users.copy()
    frontier = seed_users.copy()
    
    print(f"Starting snowball sampling with {len(seed_users)} seed users")
    
    # 2. Expand from seeds in waves until we reach target size
    wave = 1
    while len(sampled_users) < target_users and frontier:
        print(f"Wave {wave}: {len(frontier)} users in frontier, {len(sampled_users)} total sampled")
        
        new_frontier = set()
        for user in frontier:
            # Add this user's friends that we haven't seen yet
            for friend in user_friends.get(user, []):
                if friend not in sampled_users and friend not in new_frontier:
                    new_frontier.add(friend)
                    
                    # If we've reached our target, break early
                    if len(sampled_users) + len(new_frontier) >= target_users:
                        break
            
            if len(sampled_users) + len(new_frontier) >= target_users:
                break
        
        # Add new frontier to sampled users
        sampled_users.update(new_frontier)
        frontier = new_frontier
        wave += 1
        
        # Limit the frontier size if it's getting too big
        if len(frontier) > target_users // 2:
            frontier = set(random.sample(list(frontier), target_users // 4))
    
    print(f"Completed snowball sampling: {len(sampled_users)} users sampled in {wave-1} waves")
    
    # Create the sampled data
    print("Creating sampled file...")
    with open(output_file, 'w') as out_f:
        # Write header
        out_f.write(header + '\n')
        
        # Write sampled data
        count = 0
        for user_id, friends in user_friends.items():
            if user_id in sampled_users:
                # Filter friends to only include those in our sampled set
                sampled_friends = [f for f in friends if f in sampled_users]
                new_line = f"{user_id},{' '.join(sampled_friends)}"
                out_f.write(new_line + '\n')
                count += 1
                
                if count % 10000 == 0:
                    print(f"Wrote {count} users to output file...")
    
    # Check final file size
    final_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"Final file size: {final_size_mb:.2f} MB")
    print(f"Reduction ratio: {final_size_mb / original_size_mb:.2%}")
    
    # Calculate network density preservation
    original_edges = sum(len(friends) for friends in user_friends.values()) / 2
    sampled_edge_count = sum(len([f for f in friends if f in sampled_users]) 
                           for user_id, friends in user_friends.items() 
                           if user_id in sampled_users) / 2
    
    original_density = original_edges / (total_users * (total_users - 1) / 2)
    sampled_density = sampled_edge_count / (len(sampled_users) * (len(sampled_users) - 1) / 2)
    
    print(f"Original network: {total_users} users, {original_edges:.0f} edges, density {original_density:.6f}")
    print(f"Sampled network: {len(sampled_users)} users, {sampled_edge_count:.0f} edges, density {sampled_density:.6f}")
    print(f"Density ratio: {sampled_density/original_density:.2f}")

if __name__ == "__main__":
    # Configure these paths for your environment
    input_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/user_friends.csv'
    output_file = '/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/sampled_user_friends.csv'
    
    # Run the sampling
    snowball_sample_user_friends(
        input_file, 
        output_file, 
        target_size_mb=30, 
        num_seeds=10000
    )
    
    print("Sampling complete!")
