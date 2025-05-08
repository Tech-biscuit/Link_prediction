"""
Interest-Overlap Component for Event Recommendation System

This module computes similarity scores between users and events based on
word-stem profiles extracted from event descriptions and users' past interests.

The module provides two main functions:
1. build_user_profiles: Creates interest vectors for users based on their past clicks
2. compute_interest_scores: Scores candidate events against a user's profile

The similarity score produced is in the range [0,1] and represents how well
an event's content matches a user's demonstrated interests.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List
import time

class InterestParams:
    """
    Configuration parameters for the interest-overlap component.

    Attributes:
    -----------
    decay_half_life_days : float
        Half-life for exponential time decay of click weights (default: 30.0)
    weighting : str
        Choice of vector weighting: 'tfidf' or 'raw_tf' (default: 'tfidf')
    similarity : str
        Similarity metric between normalized vectors (fixed to 'cosine')
    now : datetime
        Reference time for computing click age (default: current timestamp)
    """

    def __init__(
        self,
        decay_half_life_days: float = 30.0,
        weighting: str = "tfidf",
        similarity: str = "cosine",
        now: datetime = None
    ):
        self.decay_half_life_days = decay_half_life_days
        self.weighting = weighting
        self.similarity = similarity  # Currently only cosine is supported
        self.now = now if now is not None else datetime.utcnow()

        # Validate parameters
        if weighting not in ["tfidf", "raw_tf"]:
            raise ValueError(f"Weighting must be 'tfidf' or 'raw_tf', got {weighting}")
        if similarity != "cosine":
            raise ValueError(f"Only 'cosine' similarity is currently supported, got {similarity}")


def _get_stem_columns(events_df: pd.DataFrame) -> List[str]:
    """
    Extract stem count column names from events dataframe.

    Parameters:
    -----------
    events_df : pd.DataFrame
        DataFrame containing events data

    Returns:
    --------
    List[str]
        List of column names for stem counts
    """
    # Regular stem columns are named c_1, c_2, ..., c_100
    stem_cols = [f"c_{i}" for i in range(1, 101)]

    # Add c_other if it exists
    if "c_other" in events_df.columns:
        stem_cols.append("c_other")

    # Verify that at least some stem columns exist
    existing_cols = [col for col in stem_cols if col in events_df.columns]
    if not existing_cols:
        raise ValueError("No stem count columns found in events dataframe")

    return existing_cols


def _compute_decay_weights(
    clicks_df: pd.DataFrame,
    params: InterestParams,
    verbose: bool = False
) -> pd.Series:
    """
    Compute time decay weights for user clicks.

    Parameters:
    -----------
    clicks_df : pd.DataFrame
        DataFrame containing user clicks with timestamp column
    params : InterestParams
        Configuration parameters
    verbose : bool, optional
        Whether to print verbose output (default: False)

    Returns:
    --------
    pd.Series
        Series of decay weights indexed like clicks_df
    """
    if verbose:
        print(f"Computing decay weights with half-life: {params.decay_half_life_days} days")

        # Convert timestamps to datetime if they're strings
    if clicks_df['timestamp'].dtype == 'object':
        clicks_df['timestamp'] = pd.to_datetime(clicks_df['timestamp'], format='ISO8601', errors='coerce')

        # Make timestamps timezone-naive to match params.now
    if hasattr(clicks_df['timestamp'].dt, 'tz_localize'):
        clicks_df['timestamp'] = clicks_df['timestamp'].dt.tz_localize(None)

        # Calculate age in days
    age_days = (params.now - clicks_df['timestamp']).dt.total_seconds() / (24 * 3600)

    # Apply exponential decay: w = exp(-ln(2)/half_life * age)
    decay_rate = np.log(2) / params.decay_half_life_days
    weights = np.exp(-decay_rate * age_days)

    if verbose:
        print(f"Click age statistics (days):")
        print(f"  Min: {age_days.min():.1f}")
        print(f"  Max: {age_days.max():.1f}")
        print(f"  Mean: {age_days.mean():.1f}")
        print(f"Weight statistics:")
        print(f"  Min: {weights.min():.4f}")
        print(f"  Max: {weights.max():.4f}")
        print(f"  Mean: {weights.mean():.4f}")

    return weights

def _compute_idf(events_df: pd.DataFrame, stem_cols: List[str], verbose: bool = False) -> np.ndarray:
    """
    Compute Inverse Document Frequency (IDF) values for stem columns.

    Parameters:
    -----------
    events_df : pd.DataFrame
        DataFrame containing events data
    stem_cols : List[str]
        List of column names for stem counts
    verbose : bool, optional
        Whether to print verbose output (default: False)

    Returns:
    --------
    np.ndarray
        Array of IDF values corresponding to stem_cols
    """
    if verbose:
        print(f"Computing IDF weights for {len(stem_cols)} stem columns on {len(events_df)} events")

    # Count documents where each term appears (term present if count > 0)
    df_counts = (events_df[stem_cols] > 0).sum(axis=0)

    # Compute IDF: ln(N / (1 + df))
    N = len(events_df)
    idf = np.log(N / (1 + df_counts.values))

    if verbose:
        print(f"IDF statistics:")
        print(f"  Min: {idf.min():.4f}")
        print(f"  Max: {idf.max():.4f}")
        print(f"  Mean: {idf.mean():.4f}")

    return idf


def _extract_event_vector(
    event_row: pd.Series,
    stem_cols: List[str],
    idf: np.ndarray = None,
    normalize: bool = True
) -> np.ndarray:
    """
    Extract and process stem vector from an event.

    Parameters:
    -----------
    event_row : pd.Series
        Series containing event data
    stem_cols : List[str]
        List of column names for stem counts
    idf : np.ndarray, optional
        IDF weights to apply (if None, uses raw counts)
    normalize : bool, optional
        Whether to L2-normalize the vector (default: True)

    Returns:
    --------
    np.ndarray
        Processed stem vector
    """
    # Extract raw counts
    vec = event_row[stem_cols].values.astype(float)

    # Apply TF-IDF weighting if IDF is provided
    if idf is not None:
        vec = vec * idf

    # L2 normalize if requested
    if normalize and np.sum(vec**2) > 0:
        vec = vec / np.sqrt(np.sum(vec**2))

    return vec


def build_user_profiles(
        train_df: pd.DataFrame,
        events_df: pd.DataFrame,
        params: InterestParams,
        verbose: bool = False
) -> Dict[int, np.ndarray]:
    """
    Build per-user interest vectors based on their click history.

    Parameters:
    -----------
    train_df : pd.DataFrame
        DataFrame with columns: user, event, interested, timestamp
    events_df : pd.DataFrame
        DataFrame with event data including stem counts
    params : InterestParams
        Configuration parameters
    verbose : bool, optional
        Whether to print verbose output (default: False)

    Returns:
    --------
    Dict[int, np.ndarray]
        Dictionary mapping user to their normalized interest vector
    """
    start_time = time.time()

    if verbose:
        print(f"Available columns in train_df: {train_df.columns.tolist()}")
        print(f"Building user profiles from {len(train_df)} training records")

    # 1. Extract stem count columns
    stem_cols = _get_stem_columns(events_df)

    # 2. Filter for positive clicks only
    clicks_df = train_df[train_df.interested == 1].copy()

    if verbose:
        print(f"Found {len(clicks_df)} positive interest clicks from {clicks_df['user'].nunique()} users")

    if len(clicks_df) == 0:
        return {}  # No positive clicks

    # 3. Use data-based reference time instead of current time
    latest_timestamp = pd.to_datetime(clicks_df['timestamp'], format='ISO8601').max()
    # Strip timezone info to make it timezone-naive like other timestamps
    latest_timestamp = latest_timestamp.tz_localize(None)
    reference_time = latest_timestamp + pd.Timedelta(days=1)

    if verbose:
        print(f"Using data-derived reference time: {reference_time}")

    # Create a new params object with the updated reference time
    updated_params = InterestParams(
        decay_half_life_days=params.decay_half_life_days,
        weighting=params.weighting,
        similarity=params.similarity,
        now=reference_time
    )

    # 4. Compute time decay weights with data-based reference time
    weights = _compute_decay_weights(clicks_df, updated_params, verbose)
    clicks_df['weight'] = weights

    # 5. Join with events to get stem counts
    # First convert event to same type in both dataframes
    clicks_df['event'] = clicks_df['event'].astype(str)
    events_df['event_id'] = events_df['event_id'].astype(str)

    clicks_with_stems = pd.merge(
        clicks_df,
        events_df[['event_id'] + stem_cols],
        left_on='event',
        right_on='event_id',
        how='inner'
    )

    if verbose:
        print(f"After joining with events, have {len(clicks_with_stems)} clicks with stem data")

    if len(clicks_with_stems) == 0:
        return {}  # No matches after join

    # 6. Compute IDF if using TF-IDF weighting
    idf = None
    if params.weighting == 'tfidf':
        idf = _compute_idf(events_df, stem_cols, verbose)

    # 7. Group by user and accumulate weighted vectors
    user_profiles = {}

    # Get unique users
    unique_users = clicks_with_stems['user'].unique()

    for user in unique_users:
        # Get clicks for this user
        user_clicks = clicks_with_stems[clicks_with_stems['user'] == user]

        # Initialize accumulator for this user
        profile_vec = np.zeros(len(stem_cols))

        # Process each click
        for _, click in user_clicks.iterrows():
            try:
                # Get raw count vector - check for column presence to avoid KeyError
                # Some columns might have different names after a merge
                available_cols = [col for col in stem_cols if col in click.index]
                
                if not available_cols:
                    # If stem columns aren't found with original names, check for alternative naming
                    # Pattern might be like "c_1_x", "c_1_y" after merge operations
                    potential_cols = [col for col in click.index if any(sc in col for sc in stem_cols)]
                    if potential_cols:
                        available_cols = potential_cols[:len(stem_cols)]
                    else:
                        print(f"Warning: No stem columns found for this click")
                        continue
                
                event_vec = click[available_cols].values.astype(float)
                
                # If we found fewer columns than expected, pad with zeros
                if len(available_cols) < len(stem_cols):
                    padded_vec = np.zeros(len(stem_cols))
                    padded_vec[:len(available_cols)] = event_vec
                    event_vec = padded_vec

                # Apply IDF if using TF-IDF
                if idf is not None:
                    event_vec = event_vec * idf

                # Apply time decay weight
                profile_vec += click['weight'] * event_vec
                
            except Exception as e:
                print(f"Error processing click: {e}")
                print(f"Available columns: {click.index.tolist()[:10]}...")
                continue

        # Skip if vector is all zeros
        if np.sum(profile_vec ** 2) > 0:
            # L2 normalize
            profile_vec = profile_vec / np.sqrt(np.sum(profile_vec ** 2))
            user_profiles[user] = profile_vec

    elapsed_time = time.time() - start_time

    if verbose:
        print(f"Built {len(user_profiles)} user profiles in {elapsed_time:.2f} seconds")

    return user_profiles


def compute_interest_scores(
    user: int,
    user_profiles: Dict[int, np.ndarray],
    candidate_events_df: pd.DataFrame,
    params: InterestParams,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Compute interest-overlap scores for candidate events.

    Parameters:
    -----------
    user : int
        ID of the user to compute scores for
    user_profiles : Dict[int, np.ndarray]
        Dictionary mapping user to their interest vector
    candidate_events_df : pd.DataFrame
        DataFrame containing candidate events to score
    params : InterestParams
        Configuration parameters
    verbose : bool, optional
        Whether to print verbose output (default: False)

    Returns:
    --------
    Dict[str, float]
        Dictionary mapping event to interest score ∈ [0,1]
    """
    start_time = time.time()

    if verbose:
        print(f"Computing interest scores for user {user} on {len(candidate_events_df)} events")

    # Check if user has a profile
    if user not in user_profiles:
        if verbose:
            print(f"User {user} has no interest profile, returning zero scores")
        return {str(event): 0.0 for event in candidate_events_df['event_id']}

    # Get user profile
    user_profile = user_profiles[user]
    
    if verbose:
        print(f"User profile vector shape: {user_profile.shape}")
        print(f"User profile vector norm: {np.linalg.norm(user_profile):.6f}")
        nonzeros = np.count_nonzero(user_profile)
        print(f"User profile non-zeros: {nonzeros}/{len(user_profile)} elements")
        if nonzeros > 0:
            print(f"User profile top values: {np.sort(user_profile)[-5:] if len(user_profile) >= 5 else user_profile}")

    # Extract stem columns
    try:
        stem_cols = _get_stem_columns(candidate_events_df)
        
        if verbose:
            print(f"Extracted {len(stem_cols)} stem columns from candidate events")
            print(f"First few stem columns: {stem_cols[:5]}")
            
            # Check for column presence
            present_cols = [col for col in stem_cols if col in candidate_events_df.columns]
            print(f"Found {len(present_cols)}/{len(stem_cols)} stem columns in the events dataframe")
            
            if len(present_cols) < len(stem_cols):
                print(f"Missing columns: {set(stem_cols) - set(present_cols)}")
    except Exception as e:
        if verbose:
            print(f"Error extracting stem columns: {e}")
            print(f"Event dataframe columns: {candidate_events_df.columns.tolist()}")
        return {str(event): 0.0 for event in candidate_events_df['event_id']}

    # Compute IDF if using TF-IDF weighting
    idf = None
    if params.weighting == 'tfidf':
        try:
            idf = _compute_idf(candidate_events_df, stem_cols, verbose)
        except Exception as e:
            if verbose:
                print(f"Error computing IDF: {e}, using raw term frequencies")

    # Initialize scores dictionary
    scores = {}

    # Debug: sample a few events for detailed analysis
    sample_size = min(3, len(candidate_events_df))
    sample_indices = np.random.choice(len(candidate_events_df), sample_size, replace=False) if len(candidate_events_df) > 0 else []
    
    for idx, (_, event) in enumerate(candidate_events_df.iterrows()):
        event_id = str(event['event_id'])

        # Initialize score to a default value
        score = 0.0

        try:
            # Extract and process event vector
            event_vec = _extract_event_vector(event, stem_cols, idf, normalize=True)
            
            # Additional debugging for the first few events or sampled events
            do_verbose_debug = verbose and (idx < 3 or idx in sample_indices)
            
            if do_verbose_debug:
                print(f"\nEvaluating event {event_id}:")
                print(f"Event vector shape: {event_vec.shape}")
                print(f"Event vector norm: {np.linalg.norm(event_vec):.6f}")
                nonzeros = np.count_nonzero(event_vec)
                print(f"Event vector non-zeros: {nonzeros}/{len(event_vec)} elements")
                if nonzeros > 0:
                    # Find indices of non-zero elements
                    nonzero_indices = np.nonzero(event_vec)[0]
                    print(f"Non-zero elements at indices: {nonzero_indices[:5] if len(nonzero_indices) > 5 else nonzero_indices}")
                    # Get corresponding stem columns
                    nonzero_stems = [stem_cols[idx] for idx in nonzero_indices[:5] if idx < len(stem_cols)]
                    print(f"Non-zero stems: {nonzero_stems}")
            
            # Check if shapes match between user profile and event vector
            if len(user_profile) != len(event_vec):
                if verbose and (idx == 0 or do_verbose_debug):
                    print(f"WARNING: Shape mismatch - user profile: {len(user_profile)}, event vector: {len(event_vec)}")
                # Resize vectors to match if needed
                min_length = min(len(user_profile), len(event_vec))
                user_profile_subset = user_profile[:min_length]
                event_vec_subset = event_vec[:min_length]
                
                if do_verbose_debug:
                    print(f"Using truncated vectors of length {min_length}")
            else:
                user_profile_subset = user_profile
                event_vec_subset = event_vec

            # Compute cosine similarity (dot product of normalized vectors)
            user_norm = np.linalg.norm(user_profile_subset)
            event_norm = np.linalg.norm(event_vec_subset)
            
            if user_norm > 0 and event_norm > 0:
                # Compute dot product and normalize
                dot_product = np.dot(user_profile_subset, event_vec_subset)
                if do_verbose_debug:
                    print(f"Dot product: {dot_product:.6f}")
                    print(f"User norm: {user_norm:.6f}, Event norm: {event_norm:.6f}")
                
                # Direct dot product if both vectors are already normalized
                score = dot_product
                
                # Ensure score is in [0,1] range (can slightly exceed due to numerical precision)
                score = max(0.0, min(1.0, score))
                
                if do_verbose_debug:
                    print(f"Final score: {score:.6f}")
            else:
                if do_verbose_debug:
                    print(f"Zero norm detected - user: {user_norm:.6f}, event: {event_norm:.6f}")
                score = 0.0
                
        except Exception as e:
            if verbose and (idx == 0 or do_verbose_debug):
                print(f"Error computing interest score for event {event_id}: {e}")
            score = 0.0

        scores[event_id] = score

    elapsed_time = time.time() - start_time

    if verbose:
        # Show score statistics
        if scores:
            score_values = list(scores.values())
            print(f"\nInterest score statistics:")
            print(f"  Min: {min(score_values):.6f}")
            print(f"  Max: {max(score_values):.6f}")
            print(f"  Mean: {np.mean(score_values):.6f}")
            print(f"  Non-zero scores: {sum(1 for s in score_values if s > 0)}/{len(score_values)}")
        print(f"Computed interest scores in {elapsed_time:.2f} seconds")

    return scores


def analyze_interest_scores(
    interest_scores: Dict[str, float],
    candidate_events_df: pd.DataFrame,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Analyze interest scores and return top events.

    Parameters:
    -----------
    interest_scores : Dict[str, float]
        Dictionary mapping event to score
    candidate_events_df : pd.DataFrame
        DataFrame containing candidate events
    top_n : int, optional
        Number of top events to show (default: 10)

    Returns:
    --------
    pd.DataFrame
        DataFrame with top events sorted by interest score
    """
    if not interest_scores:
        print("No interest scores to analyze")
        return pd.DataFrame()

    print(f"\nInterest score analysis for {len(interest_scores)} events:")

    # Basic statistics
    scores = list(interest_scores.values())
    print(f"Score statistics:")
    print(f"  Min: {min(scores):.6f}")
    print(f"  Max: {max(scores):.6f}")
    print(f"  Mean: {np.mean(scores):.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    print(f"  Non-zero scores: {sum(1 for s in scores if s > 0)}/{len(scores)}")

    # Create a DataFrame with the scores
    score_df = pd.DataFrame({
        'event_id': list(interest_scores.keys()),
        'interest_score': list(interest_scores.values())
    })

    # Merge with events
    candidate_events_df['event_id'] = candidate_events_df['event_id'].astype(str)
    events_with_scores = pd.merge(
        candidate_events_df,
        score_df,
        on='event_id',
        how='inner'
    )

    # Sort by score
    events_with_scores = events_with_scores.sort_values(by='interest_score', ascending=False)

    # Show top events
    top_events = events_with_scores.head(top_n)
    print(f"\nTop {len(top_events)} events by interest score:")

    for i, (_, event_row) in enumerate(top_events.iterrows(), 1):
        event_id = event_row['event_id']
        score = event_row['interest_score']

        # Extract basic event info
        event_time = event_row['start_time']
        city = event_row['city'] if pd.notna(event_row['city']) else "Unknown"
        country = event_row['country'] if pd.notna(event_row['country']) else "Unknown"

        # Print event details
        print(f"{i}. Event {event_id} ({city}, {country}, {event_time})")
        print(f"   Interest Score: {score:.6f}")

        # Show some content features if available
        stem_cols = _get_stem_columns(candidate_events_df)
        top_stems = []
        for col in stem_cols:
            if event_row[col] > 0:
                top_stems.append((col, event_row[col]))
                if len(top_stems) >= 3:
                    break

        if top_stems:
            # Cleaner approach that avoids nested f-strings
            stem_strings = []
            for col, count in top_stems:
                clean_col = col.replace("count_", "")
                stem_strings.append(f"{clean_col}:{int(count)}")
            print(f"   Top stems: {', '.join(stem_strings)}")

    return events_with_scores


def test_interest_overlap(
    train_file: str,
    events_file: str,
    user_id: int = None,
    decay_half_life_days: float = 30.0,
    top_n: int = 10,
    max_events: int = 1000
):
    """
    Test the interest-overlap component on sample data.

    Parameters:
    -----------
    train_file : str
        Path to training data file (CSV)
    events_file : str
        Path to events data file (CSV)
    user : int, optional
        Specific user ID to test (if None, picks a user with interests)
    decay_half_life_days : float, optional
        Half-life parameter for time decay (default: 30.0)
    top_n : int, optional
        Number of top events to show (default: 10)

    Returns:
    --------
    Tuple[Dict[int, np.ndarray], Dict[str, float]]
        Tuple of (user_profiles, interest_scores)
    """
    print(f"Testing interest-overlap component")
    print(f"===================================")

    # Load data
    print(f"Loading training data from {train_file}")
    train_df = pd.read_csv(train_file)

    print(f"Loading events data from {events_file}")
    events_df = pd.read_csv(events_file)

    # Initialize parameters
    params = InterestParams(
        decay_half_life_days=decay_half_life_days,
        weighting="tfidf",
        now=datetime.utcnow()
    )

    print(f"Using parameters:")
    print(f"  decay_half_life_days: {params.decay_half_life_days}")
    print(f"  weighting: {params.weighting}")
    print(f"  reference time: {params.now}")

    # Build user profiles
    user_profiles = build_user_profiles(train_df, events_df, params, verbose=True)

    # If user not specified, pick a user with a profile
    if user_id is None and user_profiles:
        user_id = list(user_profiles.keys())[0]
        print(f"Selected user {user_id} for testing")

    if user_id is not None and user_id in user_profiles:
        # Compute interest scores
        print(f"\nComputing interest scores for user {user_id}")

        # Use a sample of events for testing
        events_sample = events_df.sample(min(max_events, len(events_df)))
        print(f"Using {len(events_sample)} events sample for testing")

        interest_scores = compute_interest_scores(
            user_id, user_profiles, events_sample, params, verbose=True
        )

        # Analyze scores
        analyze_interest_scores(interest_scores, events_sample, top_n=top_n)

        return user_profiles, interest_scores
    else:
        print(f"No suitable user found for testing")
        return user_profiles, {}


if __name__ == "__main__":
    import sys

    # Default file paths - adjust as needed
    base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
    train_file = f"{base_path}train.csv"
    events_file = f"{base_path}events.csv"

    # Get user from command line if provided
    user_id = None
    if len(sys.argv) > 1:
        try:
            user_id = int(sys.argv[1])
            print(f"Using user ID from command line: {user_id}")
        except ValueError:
            print(f"Invalid user ID: {sys.argv[1]}")

    # Run test
    test_interest_overlap(train_file, events_file, user_id=user_id)
