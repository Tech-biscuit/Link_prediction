print("Testing PyCharm setup")

# Try importing pandas to make sure libraries work
import pandas as pd

# Try reading one of your CSV files
try:
    members = pd.read_csv('meta_members.csv', nrows=5)
    print("Successfully loaded sample data:")
    print(members)
except Exception as e:
    print(f"Error loading data: {e}")

