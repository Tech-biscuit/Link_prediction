import pandas as pd
import os
import sys

# Add the parent directory to path (if needed)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load the events CSV directly
events_csv_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/events.csv"
events_df = pd.read_csv(events_csv_path)

# Now this will work
print(f"Available columns in events_df: {events_df.columns.tolist()}")
