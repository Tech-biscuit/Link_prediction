import pandas as pd
import random
import re
import time
from datetime import datetime


def normalize_location(location):
    """
    Normalize location string by converting to lowercase, removing extra spaces,
    and standardizing format.

    Parameters:
    -----------
    location : str
        The location string to normalize

    Returns:
    --------
    str
        Normalized location string
    """
    if pd.isna(location) or location.strip() == '':
        return ''

    # Convert to lowercase and remove extra spaces
    normalized = re.sub(r'\s+', ' ', location.lower().strip())
    return normalized


def filter_events_for_user(user_id, users_file, events_file, chunk_size=10000,
                           geo_filter=True, city_match_only=False):
    """
    Filter events for a specific user based on temporal and geographic constraints.
    Uses vectorized operations for much better performance.

    Parameters:
    -----------
    user_id : int
        The ID of the user
    users_file : str
        Path to the users.csv file
    events_file : str
        Path to the events.csv file
    chunk_size : int, optional
        Size of chunks to process events file (default: 10000)
    geo_filter : bool, optional
        Whether to apply geographic filtering (default: True)
    city_match_only : bool, optional
        If True, only include events with exact city match (default: False)

    Returns:
    --------
    pandas.DataFrame
        A DataFrame containing filtered events relevant to the user
    """
    start_time = time.time()

    # Get user information
    users_df = pd.read_csv(users_file)
    user_row = users_df[users_df['user_id'] == user_id]

    if user_row.empty:
        print(f"User {user_id} not found in the users file.")
        return pd.DataFrame()

    # Extract user join date and location
    join_date = pd.to_datetime(user_row['joinedAt'].iloc[0])
    user_location = user_row['location'].iloc[0] if pd.notna(user_row['location'].iloc[0]) else None

    print(f"User {user_id} joined at: {join_date}")
    print(f"User location: {user_location}")

    # Normalize user location and extract tokens
    has_location = user_location is not None and user_location.strip() != ""
    if has_location:
        normalized_user_location = normalize_location(user_location)
        user_tokens = normalized_user_location.split()
        print(f"User location tokens: {user_tokens}")
        if len(user_tokens) > 0:
            user_city = user_tokens[0]  # First token is typically the city
        else:
            user_city = ""
            has_location = False  # Empty tokens means no usable location
    else:
        user_city = ""
        user_tokens = []

    # Process events file in chunks
    filtered_chunks = []
    total_events = 0
    post_join_events = 0
    geo_filtered_events = 0

    chunk_times = []

    for i, chunk in enumerate(pd.read_csv(events_file, chunksize=chunk_size)):
        chunk_start = time.time()
        total_events += len(chunk)

        # 1. Temporal filtering - vectorized
        chunk['start_time'] = pd.to_datetime(chunk['start_time'], errors='coerce')
        chunk = chunk.dropna(subset=['start_time'])  # Remove rows with invalid dates
        temporal_filtered = chunk[chunk['start_time'] > join_date].copy()  # Create explicit copy
        post_join_events += len(temporal_filtered)

        # 2. Geographic filtering (if enabled and user has location)
        if geo_filter and has_location and not temporal_filtered.empty:
            # Prepare location data for vectorized operations
            # Combine city, state, country into a single location field
            temporal_filtered['location'] = (
                    temporal_filtered['city'].fillna('') + ' ' +
                    temporal_filtered['state'].fillna('') + ' ' +
                    temporal_filtered['country'].fillna('')
            )

            # Normalize all locations at once
            temporal_filtered['normalized_location'] = temporal_filtered['location'].apply(normalize_location)

            # City matching (first token match)
            if city_match_only:
                # Extract first word from normalized locations
                temporal_filtered['event_city'] = temporal_filtered['normalized_location'].str.split().str[0]
                # Filter events in the same city
                geo_filtered = temporal_filtered[temporal_filtered['event_city'] == user_city]

            else:
                # Check for any token match using vectorized string operations
                match_mask = False
                for token in user_tokens:
                    # Use string contains which is much faster than splitting and comparing
                    match_mask = match_mask | temporal_filtered['normalized_location'].str.contains(
                        r'\b' + re.escape(token) + r'\b', regex=True)

                geo_filtered = temporal_filtered[match_mask]

            geo_filtered_events += len(geo_filtered)
            filtered_chunks.append(geo_filtered)
        else:
            # If geo filtering is disabled or user has no location, use temporal filtering only
            filtered_chunks.append(temporal_filtered)
            geo_filtered_events += len(temporal_filtered)

        # Measure chunk processing time
        chunk_end = time.time()
        chunk_time = chunk_end - chunk_start
        chunk_times.append(chunk_time)

        # Progress update with timing info
        if (i + 1) % 10 == 0:
            avg_chunk_time = sum(chunk_times[-10:]) / 10
            if geo_filter and has_location:
                print(
                    f"Processed {total_events} events, {post_join_events} after join date, {geo_filtered_events} geographically relevant (avg {avg_chunk_time:.2f}s per chunk)")
            else:
                print(
                    f"Processed {total_events} events, {post_join_events} after join date (avg {avg_chunk_time:.2f}s per chunk)")

    # Combine filtered chunks
    if filtered_chunks:
        result = pd.concat(filtered_chunks)

        # Print final statistics
        total_time = time.time() - start_time
        if geo_filter and has_location:
            print(f"\nFiltering results:")
            print(f"  Total events processed: {total_events}")
            print(f"  Events after join date: {post_join_events} ({post_join_events / total_events:.1%})")
            print(
                f"  Geographically relevant events: {len(result)} ({len(result) / post_join_events:.1%} of post-join events)")
            print(f"  Total filtering: {len(result) / total_events:.1%} of original events kept")
        else:
            print(f"\nFiltering results:")
            print(f"  Total events processed: {total_events}")
            print(f"  Events after join date: {len(result)} ({len(result) / total_events:.1%})")

        print(f"Total processing time: {total_time:.2f} seconds")

        return result
    else:
        print("No events found that match the filtering criteria.")
        return pd.DataFrame()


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
    users_file = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/users.csv"
    events_file = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/untitled folder/events.csv"

    # Select a random user
    random_user_id = select_random_user(users_file)

    # Filter events for the randomly selected user
    filtered_events = filter_events_for_user(
        random_user_id,
        users_file,
        events_file,
        geo_filter=True,
        city_match_only=False
    )

    # Print sample of resulting events
    if not filtered_events.empty:
        print("\nSample of filtered events:")
        sample_cols = ['event_id', 'start_time', 'city', 'state', 'country']
        print(filtered_events[sample_cols].sample(min(5, len(filtered_events))))
