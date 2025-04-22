# demographics.py

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple

# Configurable Parameters
CURRENT_YEAR = 2025
AGE_BUCKETS = [0, 20, 30, 40, 50, float('inf')]
BUCKET_CENTERS = [15, 25, 35, 45, 60]
AGE_CUTOFF_YEARS = 20.0
TOP_N_LANGUAGES = 10

# ----------------------------------------------------------------------------
# 1. Load & preprocess user demographics
# ----------------------------------------------------------------------------

def load_user_demographics(
    users_file: str,
    top_n_languages: int = TOP_N_LANGUAGES,
    current_year: int = CURRENT_YEAR
) -> Tuple[pd.DataFrame, List[str]]:
    """
    - Reads `users.csv`
    - Computes each user's age = current_year - birthyear
    - Assigns `age_bucket` ∈ {0..4} according to AGE_BUCKETS
    - Extracts `lang_code` = two‐letter prefix of `locale`
    - Identifies the top_n_languages most frequent codes; maps all others to 'other'
    
    Returns:
      user_demo_df : DataFrame indexed by user_id with columns:
        * age_bucket: int in [0..4]
        * lang_code : str in languages list
      languages : List[str] of length L = top_n_languages + 1
    """
    print(f"Loading user demographics from {users_file}...")
    
    # Read users data
    try:
        users_df = pd.read_csv(users_file)
        print(f"Loaded {len(users_df)} user records.")
    except Exception as e:
        print(f"Error loading users file: {e}")
        return pd.DataFrame(columns=['age_bucket', 'lang_code', 'age']).set_index('user_id'), ['other']
    
    # Compute age and assign to buckets
    print("Computing ages and assigning to buckets...")
    
    # Convert birthyear to numeric, handle errors as NaN
    users_df['age'] = pd.to_numeric(users_df['birthyear'], errors='coerce')
    
    # Calculate age from birthyear
    users_df['age'] = users_df['age'].apply(lambda x: current_year - x if pd.notna(x) else None)
    
    # Define a function to assign age bucket
    def assign_age_bucket(age):
        if pd.isna(age):
            return None
        for i in range(len(AGE_BUCKETS) - 1):
            if AGE_BUCKETS[i] <= age < AGE_BUCKETS[i + 1]:
                return i
        return None
    
    users_df['age_bucket'] = users_df['age'].apply(assign_age_bucket)
    
    # Extract language code from locale
    print("Extracting language codes from locales...")
    
    def extract_lang_code(locale):
        if pd.isna(locale):
            return None
        try:
            # Split by underscore or hyphen and take first part
            parts = str(locale).replace('-', '_').split('_')
            return parts[0].lower() if parts else None
        except (IndexError, AttributeError):
            return None
    
    users_df['lang_code'] = users_df['locale'].apply(extract_lang_code)
    
    # Identify top N languages
    print(f"Identifying top {top_n_languages} languages...")
    lang_counts = users_df['lang_code'].value_counts()
    top_langs = lang_counts.head(top_n_languages).index.tolist()
    
    print(f"Top languages: {', '.join(top_langs)}")
    
    # Map other languages to 'other'
    users_df['lang_code'] = users_df['lang_code'].apply(
        lambda x: x if pd.notna(x) and x in top_langs else 'other'
    )
    
    # Create final list of languages (top N + 'other')
    languages = top_langs + ['other']
    
    # Create final user demographics dataframe
    user_demo_df = users_df[['user_id', 'age_bucket', 'lang_code', 'age']].set_index('user_id')
    
    # Print statistics
    age_stats = users_df['age_bucket'].value_counts().sort_index()
    print("Age bucket distribution:")
    for bucket, count in age_stats.items():
        if pd.notna(bucket):
            age_range = f"{AGE_BUCKETS[int(bucket)]}–{AGE_BUCKETS[int(bucket)+1]-1}" if bucket < 4 else "50+"
            print(f"  Bucket {int(bucket)} ({age_range}): {count} users")
    
    print(f"Created user demographics dataframe with {len(user_demo_df)} users and {len(languages)} languages.")
    
    return user_demo_df, languages

# ----------------------------------------------------------------------------
# 2. Build per‐event demographic profiles
# ----------------------------------------------------------------------------

def build_event_profiles(
    filtered_events: pd.DataFrame,
    event_attendees: Dict[str, Dict[str, set]],
    user_demo_df: pd.DataFrame,
    languages: List[str]
) -> Dict[str, Dict[str, List[float]]]:
    """
    For each event_id in filtered_events:
      1. Collect attendee IDs = yes ∪ maybe
      2. If empty, fallback to the event creator's demographics
      3. Compute:
         - age_dist  : List[float] length B summing to 1.0
         - lang_dist : List[float] length L summing to 1.0
    
    Returns:
      event_profiles: {
        event_id: {
          'age_dist' : [...],  # length B
          'lang_dist': [...]   # length L
        }, …
      }
    """
    print(f"Building demographic profiles for {len(filtered_events)} events...")
    
    event_profiles = {}
    total_attendees_processed = 0
    events_with_no_attendees = 0
    
    for _, event_row in filtered_events.iterrows():
        event_id = str(event_row['event_id'])
        creator_id = event_row['user_id'] if 'user_id' in event_row else None
        
        # Get attendees
        attendees = set()
        if event_id in event_attendees:
            attendees.update(event_attendees[event_id].get('yes', set()))
            attendees.update(event_attendees[event_id].get('maybe', set()))
        
        # If no attendees, fallback to creator
        if not attendees and creator_id is not None:
            attendees.add(creator_id)
            events_with_no_attendees += 1
        
        # Initialize distributions
        age_dist = [0.0] * len(BUCKET_CENTERS)  # 5 age buckets
        lang_dist = [0.0] * len(languages)      # top_n_languages + 'other'
        
        # Count attendees with valid demographic data
        valid_attendees = 0
        
        # Process each attendee
        for attendee_id in attendees:
            if attendee_id in user_demo_df.index:
                attendee_data = user_demo_df.loc[attendee_id]
                
                # Add to age distribution if available
                if pd.notna(attendee_data['age_bucket']):
                    bucket = int(attendee_data['age_bucket'])
                    age_dist[bucket] += 1
                
                # Add to language distribution if available
                if pd.notna(attendee_data['lang_code']):
                    lang = attendee_data['lang_code']
                    lang_idx = languages.index(lang) if lang in languages else languages.index('other')
                    lang_dist[lang_idx] += 1
                
                valid_attendees += 1
        
        # Normalize distributions if we have valid attendees
        if valid_attendees > 0:
            # Normalize to create probability distributions
            age_dist = [x / valid_attendees for x in age_dist]
            lang_dist = [x / valid_attendees for x in lang_dist]
        else:
            # Uniform distributions if no valid data
            age_dist = [1.0 / len(age_dist)] * len(age_dist)
            lang_dist = [1.0 / len(lang_dist)] * len(lang_dist)
        
        # Store profiles
        event_profiles[event_id] = {
            'age_dist': age_dist,
            'lang_dist': lang_dist,
            'attendee_count': len(attendees),
            'valid_attendee_count': valid_attendees
        }
        
        total_attendees_processed += len(attendees)
    
    # Print statistics
    print(f"Processed {total_attendees_processed} total attendees across {len(event_profiles)} events.")
    print(f"Events with no attendees (using creator only): {events_with_no_attendees}")
    
    avg_valid_attendees = np.mean([p['valid_attendee_count'] for p in event_profiles.values()])
    print(f"Average valid attendees per event: {avg_valid_attendees:.2f}")
    
    return event_profiles

# ----------------------------------------------------------------------------
# 3. Linear age‐kernel
# ----------------------------------------------------------------------------

def K_linear(d: float, D_max: float = AGE_CUTOFF_YEARS) -> float:
    """
    Linear kernel:
      K(d) = max(0, 1 - d / D_max)
    """
    return max(0, 1 - d / D_max)

# ----------------------------------------------------------------------------
# 4. Score one user/event on demographics
# ----------------------------------------------------------------------------

def score_user_event(
    user_id: int,
    event_id: str,
    user_demo_df: pd.DataFrame,
    event_profiles: Dict[str, Dict[str, List[float]]],
    languages: List[str],
    w_age: float,
    w_lang: float
) -> float:
    """
    1. Lookup user's age_bucket and lang_code in user_demo_df
       a_u = current_year - birthyear  (for kernel)
    2. Retrieve event's age_dist & lang_dist
    3. Compute s_age:
         s_age = sum_{b=0..4} age_dist[b] * K_linear(|a_u - BUCKET_CENTERS[b]|)
    4. Compute s_lang:
         idx = languages.index(user_demo_df.loc[user_id,'lang_code'])
         s_lang = lang_dist[idx]
    5. Return combined score:
         return w_age*s_age + w_lang*s_lang
    """
    # Check if user and event exist in our data
    if user_id not in user_demo_df.index:
        return 0.0
    
    if event_id not in event_profiles:
        return 0.0
    
    # Get user demographics
    user_data = user_demo_df.loc[user_id]
    
    # Get event profile
    event_profile = event_profiles[event_id]
    
    # Compute age similarity score
    s_age = 0.0
    if pd.notna(user_data['age']):
        user_age = user_data['age']
        # For each age bucket, calculate kernel similarity
        for b in range(len(BUCKET_CENTERS)):
            # Weight by the proportion of attendees in this bucket
            bucket_weight = event_profile['age_dist'][b]
            # Calculate age difference and apply kernel
            age_diff = abs(user_age - BUCKET_CENTERS[b])
            similarity = K_linear(age_diff)
            # Add weighted contribution
            s_age += bucket_weight * similarity
    
    # Compute language similarity score
    s_lang = 0.0
    if pd.notna(user_data['lang_code']):
        user_lang = user_data['lang_code']
        # Find index of user's language in our language list
        if user_lang in languages:
            idx = languages.index(user_lang)
        else:
            idx = languages.index('other')  # Fallback to 'other'
        
        # Score is directly the proportion of attendees with the same language
        s_lang = event_profile['lang_dist'][idx]
    
    # Combine scores with weights
    final_score = w_age * s_age + w_lang * s_lang
    
    return final_score

# ----------------------------------------------------------------------------
# 5. Batch scoring for all candidate events
# ----------------------------------------------------------------------------

def compute_demographics_scores(
    user_id: int,
    event_ids: List[str],
    user_demo_df: pd.DataFrame,
    event_profiles: Dict[str, Dict[str, List[float]]],
    languages: List[str],
    w_age: float,
    w_lang: float
) -> Dict[str, float]:
    """
    Returns:
      { event_id: score_user_event(...) for each event_id in event_ids }
    """
    print(f"Computing demographic scores for user {user_id} across {len(event_ids)} events...")
    
    scores = {}
    
    # Check if user exists in demographics dataframe
    if user_id not in user_demo_df.index:
        print(f"Warning: User {user_id} not found in demographics data. Returning zero scores.")
        return {event_id: 0.0 for event_id in event_ids}
    
    # Get user data for logging
    user_data = user_demo_df.loc[user_id]
    user_age = user_data['age'] if pd.notna(user_data['age']) else "Unknown"
    user_lang = user_data['lang_code'] if pd.notna(user_data['lang_code']) else "Unknown"
    
    print(f"User demographics - Age: {user_age}, Language: {user_lang}")
    print(f"Using weights - Age: {w_age}, Language: {w_lang}")
    
    # Score each event
    for event_id in event_ids:
        scores[event_id] = score_user_event(
            user_id,
            event_id,
            user_demo_df,
            event_profiles,
            languages,
            w_age,
            w_lang
        )
    
    # Print score statistics
    if scores:
        score_values = list(scores.values())
        print(f"Score statistics - Min: {min(score_values):.4f}, Max: {max(score_values):.4f}, "
              f"Avg: {np.mean(score_values):.4f}")
    
    return scores

# ----------------------------------------------------------------------------
# 6. Helper function for analysis
# ----------------------------------------------------------------------------

def analyze_demographic_scores(
    demographic_scores: Dict[str, float],
    filtered_events: pd.DataFrame,
    top_n: int = 10
) -> pd.DataFrame:
    """
    Analyze demographic scores and return top events.
    
    Parameters:
    -----------
    demographic_scores : dict
        Dictionary mapping event IDs to scores
    filtered_events : pandas.DataFrame
        DataFrame of events
    top_n : int, optional
        Number of top events to return (default: 10)
        
    Returns:
    --------
    pandas.DataFrame
        DataFrame of top events with demographic scores
    """
    if not demographic_scores:
        print("No demographic scores to analyze")
        return pd.DataFrame()
    
    print(f"\nDemographic score analysis for {len(demographic_scores)} events:")
    
    # Basic statistics
    scores = list(demographic_scores.values())
    print(f"Score statistics:")
    print(f"  Min: {min(scores):.6f}")
    print(f"  Max: {max(scores):.6f}")
    print(f"  Mean: {np.mean(scores):.6f}")
    print(f"  Median: {np.median(scores):.6f}")
    print(f"  Non-zero scores: {sum(1 for s in scores if s > 0)}/{len(scores)}")
    
    # Create a DataFrame with the scores
    score_df = pd.DataFrame({
        'event_id': list(demographic_scores.keys()),
        'demographic_score': list(demographic_scores.values())
    })
    
    # Merge with filtered events
    filtered_events['event_id'] = filtered_events['event_id'].astype(str)
    events_with_scores = pd.merge(
        filtered_events,
        score_df,
        on='event_id',
        how='inner'
    )
    
    # Sort by demographic score
    events_with_scores = events_with_scores.sort_values(by='demographic_score', ascending=False)
    
    # Top events by demographic score
    top_events = events_with_scores.head(top_n)
    print(f"\nTop {len(top_events)} events by demographic score:")
    
    for i, (_, event) in enumerate(top_events.iterrows(), 1):
        event_id = event['event_id']
        score = event['demographic_score']
        
        # Extract basic event info
        event_time = event['start_time']
        city = event['city'] if pd.notna(event['city']) else "Unknown"
        country = event['country'] if pd.notna(event['country']) else "Unknown"
        
        # Print event details
        print(f"{i}. Event {event_id} ({city}, {country}, {event_time})")
        print(f"   Demographic Score: {score:.6f}")
    
    return events_with_scores
