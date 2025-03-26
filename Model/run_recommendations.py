# Create a new file called run_recommendations_with_logging.py
from simple_recommendation_model import load_data, create_social_network, create_user_profiles, recommend_events
import time

# Start timing
start_time = time.time()

print("Starting recommendation process...")
print(f"[{time.time() - start_time:.2f}s] Loading data...")
members_df, events_df, groups_df, rsvps_df, member_edges_df, member_group_df = load_data()
print(f"[{time.time() - start_time:.2f}s] Data loaded successfully!")

print(f"[{time.time() - start_time:.2f}s] Creating social network (this might take a while)...")
social_network = create_social_network(member_edges_df)
print(f"[{time.time() - start_time:.2f}s] Social network created!")

print(f"[{time.time() - start_time:.2f}s] Building user profiles (this can take several minutes)...")
user_profiles = create_user_profiles(members_df, rsvps_df, events_df, groups_df, member_group_df)
print(f"[{time.time() - start_time:."
      f"2f}s] User profiles built!")

# Replace with a user ID from your dataset
user_id = 8386  # Using the user "Tim" from Nashville as an example

print(f"[{time.time() - start_time:.2f}s] Generating recommendations for user {user_id}...")
recommendations = recommend_events(user_id, user_profiles, events_df, groups_df, social_network, rsvps_df, top_n=10)
print(f"[{time.time() - start_time:.2f}s] Recommendations generated!")

# Display recommendations
print(f"\nTop recommendations for user {user_id}:")
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec['name']} ({rec['group_name']}) - Score: {rec['score']:.4f}")
    print(f"   Category: {rec['category']}")
    print(f"   Time: {rec['time']}")
    print(f"   Friends attending: {rec['num_friends_attending']}")
    print()

print(f"Total execution time: {time.time() - start_time:.2f} seconds")