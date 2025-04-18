import pandas as pd
import os

# Path to the CSV file
file_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/event_attendees.csv"

print(f"File exists: {os.path.exists(file_path)}")
print(f"File size: {os.path.getsize(file_path) / (1024*1024):.2f} MB")

# Try to read the first few rows to inspect headers and structure
try:
    # First, just try to get column names
    print("\nReading column names only:")
    df_headers = pd.read_csv(file_path, nrows=0)
    print(f"Column names: {df_headers.columns.tolist()}")
    
    # Now read a small sample
    print("\nReading first 5 rows:")
    df_sample = pd.read_csv(file_path, nrows=5)
    
    # Print column info
    print("\nColumn information:")
    for col in df_sample.columns:
        print(f"- {col}: {df_sample[col].dtype}")
    
    # Print sample data
    print("\nSample data:")
    print(df_sample)
    
    # Check for any null values in the sample
    print("\nNull values in sample:")
    print(df_sample.isnull().sum())
    
except Exception as e:
    print(f"Error reading CSV: {e}")
    
    # Try with different delimiters
    print("\nAttempting with different delimiters...")
    for delimiter in [',', ';', '\t', '|']:
        try:
            print(f"\nTrying delimiter: '{delimiter}'")
            df_test = pd.read_csv(file_path, sep=delimiter, nrows=1)
            print(f"Columns with delimiter '{delimiter}': {df_test.columns.tolist()}")
        except Exception as e:
            print(f"Failed with delimiter '{delimiter}': {e}")
            
    # Try with explicit encoding options
    print("\nAttempting with different encodings...")
    for encoding in ['utf-8', 'latin1', 'ISO-8859-1']:
        try:
            print(f"\nTrying encoding: {encoding}")
            df_test = pd.read_csv(file_path, encoding=encoding, nrows=1)
            print(f"Successfully read with encoding {encoding}")
            print(f"Columns: {df_test.columns.tolist()}")
        except Exception as e:
            print(f"Failed with encoding {encoding}: {e}")
