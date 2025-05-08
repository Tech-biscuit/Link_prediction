# logistic_baseline.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import time
import pickle
import os
import sys
import re
import random

# Add Model directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your existing modules
from Model.demographics_module import load_user_demographics, build_event_profiles, score_user_event, \
    compute_demographics_scores
from Model.interest_overlap import build_user_profiles, compute_interest_scores, InterestParams
from Model.temporal_geo_filter import normalize_location # Import only the normalize_location function
from Model.temporal_overlap import time_compat_scores
from Model.event_ranker import extract_attendee_lists, compute_social_scores_for_events
from Model.link_prediction import get_link_predictor


class LogisticBaseline:
    """
    Logistic regression baseline for event recommendation.
    Uses only the four component scores to maintain experimental rigor.
    """

    def __init__(self, base_path, verbose=True):
        self.base_path = base_path
        self.verbose = verbose

        # File paths
        self.users_file = f"{base_path}users.csv"
        self.events_file = f"{base_path}events.csv"
        self.train_file = f"{base_path}train.csv"
        self.test_file = f"{base_path}test.csv"
        self.user_friends_file = f"{base_path}user_friends.csv"
        self.event_attendees_file = f"{base_path}event_attendees.csv"
        self.graph_file = f"{base_path}user_graph.gpickle"

        # Pre-computed data
        self.user_graph = None
        self.user_demographics = None
        self.languages = None
        self.user_interest_profiles = None
        self.event_attendees = None
        self.event_demographics = None
        self.user_yes_history = None
        self.events_df = None
        
        # New attributes for optimized filtering
        self.users_df = None
        self.all_events_df = None
        self.geo_filter_enabled = True
        self.city_match_only = False

        # Model
        self.model = None
        self.scaler = StandardScaler()

    def load_and_precompute(self):
        """Load all required data and pre-compute component inputs."""
        if self.verbose:
            print("Loading and pre-computing data...")

        # Load user graph
        try:
            with open(self.graph_file, 'rb') as f:
                self.user_graph = pickle.load(f)
            if self.verbose:
                print(f"Loaded user graph with {self.user_graph.number_of_nodes()} nodes")
        except Exception as e:
            print(f"Warning: Could not load user graph: {e}")
            self.user_graph = None
            
        # Verify data integration between training events and main events dataset
        train_overlap_pct = self._verify_data_integration()
        if train_overlap_pct < 70 and self.verbose:
            print("\nWARNING: Low overlap between training events and events dataset")
            print("This suggests potential data integration issues that may affect model performance")

        # Load and preprocess users dataframe
        try:
            self.users_df = pd.read_csv(self.users_file)
            # Convert joinedAt to datetime
            self.users_df['joinedAt'] = pd.to_datetime(self.users_df['joinedAt'], errors='coerce')
            # Normalize user locations
            self.users_df['normalized_location'] = self.users_df['location'].apply(
                lambda loc: normalize_location(loc) if pd.notna(loc) else '')
            # Extract city (first token) from normalized location
            self.users_df['city'] = self.users_df['normalized_location'].str.split().str[0]
            # Set user_id as index for faster lookups
            self.users_df.set_index('user_id', inplace=True)
            
            if self.verbose:
                print(f"Loaded and preprocessed users dataframe with {len(self.users_df)} users")
        except Exception as e:
            print(f"Error loading users file: {e}")
            self.users_df = pd.DataFrame()
        
        # Load events dataframe
        try:
            self.events_df = pd.read_csv(self.events_file)
            if self.verbose:
                print(f"Loaded events dataframe with {len(self.events_df)} events")
        except Exception as e:
            print(f"Error loading events file: {e}")
            self.events_df = pd.DataFrame()

        # Load train dataframe
        train_df = pd.read_csv(self.train_file)
        if self.verbose:
            print(f"Loaded training dataframe with {len(train_df)} rows")
        
        # ============= DATA MERGING =============
        # Merge training data with event details
        if self.verbose:
            print("\nMerging training data with event details...")

        # Ensure event IDs are strings for consistent matching
        train_df['event'] = train_df['event'].astype(str)
        self.events_df['event_id'] = self.events_df['event_id'].astype(str)
        
        # Merge train.csv with events.csv
        self.merged_train_df = train_df.merge(
            self.events_df,
            left_on='event',
            right_on='event_id',
            how='inner'  # Only keep matches
        )

        if self.verbose:
            print(f"Merged {len(self.merged_train_df)} records from {len(train_df)} training records")
            print(f"Match rate: {len(self.merged_train_df)/len(train_df)*100:.1f}%")

            # Check if merge was successful
            if len(self.merged_train_df) == 0:
                print("WARNING: No matches found after merging. Check if event IDs match correctly.")
            
            # Print schema information for debugging
            print("\nMerged training dataframe columns and types:")
            print(self.merged_train_df.dtypes)
        # ============= END OF DATA MERGING =============
            
        # Create fully preprocessed events dataframe for filtering (from the merged events data)
        try:
            # Create a copy of events_df for filtering purposes
            self.all_events_df = self.events_df.copy()
            # Convert start_time to datetime
            self.all_events_df['start_time'] = pd.to_datetime(self.all_events_df['start_time'], 
                                                            errors='coerce')
            # Drop rows with invalid dates
            self.all_events_df = self.all_events_df.dropna(subset=['start_time'])
            
            # Create normalized location field by combining city, state, country
            self.all_events_df['location'] = (
                self.all_events_df['city'].fillna('') + ' ' +
                self.all_events_df['state'].fillna('') + ' ' +
                self.all_events_df['country'].fillna('')
            )
            # Normalize event locations
            self.all_events_df['normalized_location'] = self.all_events_df['location'].apply(normalize_location)
            # Extract city (first token) from normalized location for faster city matching
            self.all_events_df['city_norm'] = self.all_events_df['normalized_location'].str.split().str[0]
            
            if self.verbose:
                print(f"Preprocessed events dataframe with {len(self.all_events_df)} events")
        except Exception as e:
            print(f"Error preprocessing events dataframe: {e}")
            self.all_events_df = pd.DataFrame()

        # Load user demographics
        self.user_demographics, self.languages = load_user_demographics(self.users_file)

        # Build user interest profiles - ensure stem columns are preserved correctly
        params = InterestParams(decay_half_life_days=30.0, weighting="tfidf")
        
        # First, ensure events_df has consistent column naming
        stem_cols = [f"c_{i}" for i in range(1, 101) if f"c_{i}" in self.events_df.columns]
        if 'c_other' in self.events_df.columns:
            stem_cols.append('c_other')
        
        # Create a copy with just the needed columns to avoid name conflicts
        events_slim = self.events_df[['event_id'] + stem_cols].copy()
        
        # Convert to consistent ID types
        self.merged_train_df['event'] = self.merged_train_df['event'].astype(str)
        events_slim['event_id'] = events_slim['event_id'].astype(str)
        
        if self.verbose:
            print(f"Building user interest profiles with {len(stem_cols)} stem columns")
            print(f"First 3 stem columns: {stem_cols[:3]}")
        
        self.user_interest_profiles = build_user_profiles(
            self.merged_train_df, 
            events_slim, 
            params,
            verbose=self.verbose
        )

        # Instead of processing ALL events, only process those that appear in train/test
        if self.verbose:
            print("\nPrefiltering events to only those in train/test datasets...")

        # Get event IDs from both train and test datasets
        train_events = set(train_df['event'].astype(str))
        test_df = pd.read_csv(self.test_file)
        test_events = set(test_df['event'].astype(str))
        train_test_events = train_events.union(test_events)

        if self.verbose:
            print(f"Found {len(train_test_events)} unique events in train/test datasets")

        # Filter events to only those in train/test
        relevant_events = self.events_df[
            self.events_df['event_id'].astype(str).isin(train_test_events)
        ]

        if self.verbose:
            print(f"Processing {len(relevant_events)} relevant events " +
                  f"out of {len(self.events_df)} total events")

        # Extract event attendees only for relevant events
        self.event_attendees = extract_attendee_lists(
            self.event_attendees_file,
            relevant_events  # Only process relevant events
        )

        # Build event demographic profiles only for relevant events
        self.event_demographics = build_event_profiles(
            relevant_events,
            self.event_attendees,
            self.user_demographics,
            self.languages
        )

        # Extract user 'yes' history for temporal component - use merged_train_df
        self.user_yes_history = self._extract_user_yes_history(self.merged_train_df)

        if self.verbose:
            print("Pre-computation completed successfully")
    
    def _get_relevant_event_ids_for_user(self, user_id: int) -> set:
        """
        Get relevant event IDs for a user using in-memory filtering.
        This replaces the external filter_events_for_user function.
        
        Parameters:
        -----------
        user_id : int
            The ID of the user
            
        Returns:
        --------
        set
            A set of event IDs (as strings) that are relevant to the user
        """
        # Verify that required dataframes are loaded
        if self.users_df is None or self.all_events_df is None:
            if self.verbose:
                print(f"Warning: Users or events dataframe not loaded. Call load_and_precompute first.")
            return set()
        
        start_time = time.time()
        
        # Get user data
        try:
            user_data = self.users_df.loc[user_id]
        except KeyError:
            if self.verbose:
                print(f"User {user_id} not found in users dataframe.")
            return set()
        
        # Get user join date
        user_join_date = user_data['joinedAt']
        if pd.isna(user_join_date):
            if self.verbose:
                print(f"User {user_id} has no valid join date.")
            user_join_date = pd.Timestamp.min  # Use minimum date to include all events
        
        # Get user location information
        user_location = user_data['normalized_location']
        has_location = user_location is not None and user_location.strip() != ""
        
        if has_location:
            user_tokens = user_location.split()
            user_city = user_data['city'] if 'city' in user_data and pd.notna(user_data['city']) else ""
        else:
            user_tokens = []
            user_city = ""
        
        if self.verbose:
            print(f"User {user_id} joined at: {user_join_date}")
            print(f"User location: {user_location if has_location else 'None'}")
            if has_location:
                print(f"User location tokens: {user_tokens}")
        
        # Start with all events
        events_subset = self.all_events_df
        
        # Apply temporal filtering
        events_subset = events_subset[events_subset['start_time'] > user_join_date]
        post_join_events = len(events_subset)
        
        # Apply geographic filtering if enabled and user has location
        if self.geo_filter_enabled and has_location and not events_subset.empty:
            if self.city_match_only and user_city:
                # City matching (first token match)
                geo_filtered = events_subset[events_subset['city_norm'] == user_city]
            elif user_tokens:
                # Check for any token match using vectorized string operations
                match_mask = False
                for token in user_tokens:
                    # Use string contains for faster matching
                    match_mask = match_mask | events_subset['normalized_location'].str.contains(
                        r'\b' + re.escape(token) + r'\b', regex=True, na=False)
                
                geo_filtered = events_subset[match_mask]
            else:
                geo_filtered = events_subset
            
            events_subset = geo_filtered
        
        # Convert event IDs to strings and return as a set
        relevant_event_ids = set(events_subset['event_id'].astype(str))
        
        # Print statistics if verbose
        if self.verbose:
            total_time = time.time() - start_time
            print(f"\nFiltering results for user {user_id}:")
            print(f"  Total events: {len(self.all_events_df)}")
            print(f"  Events after join date: {post_join_events}")
            print(f"  Final filtered events: {len(relevant_event_ids)}")
            print(f"  Processing time: {total_time:.2f} seconds")
        
        return relevant_event_ids

    def _normalize_id(self, event_id):
        """
        Normalize event ID to improve matching between datasets.
        
        Parameters:
        -----------
        event_id : str or int or float
            The event ID to normalize
            
        Returns:
        --------
        str
            Normalized event ID string
        """
        if event_id is None:
            return ""

        # Convert to string and strip whitespace
        event_id = str(event_id).strip()

        # Handle potential numeric formatting differences
        if event_id.isdigit():
            # Remove leading zeros if present
            event_id = str(int(event_id))

        return event_id
        
    def _verify_data_integration(self):
        """
        Verify overlap between training events and main events dataset.
        
        Returns:
        --------
        float
            Percentage of training events found in the events dataset
        """
        # Load events.csv if not already loaded
        if self.events_df is None or self.events_df.empty:
            try:
                self.events_df = pd.read_csv(self.events_file)
            except Exception as e:
                print(f"Error loading events file: {e}")
                return 0.0
        
        # Load training data
        try:
            train_df = pd.read_csv(self.train_file)
        except Exception as e:
            print(f"Error loading training file: {e}")
            return 0.0
        
        # Normalize event IDs from both datasets
        train_events = set(train_df['event'].astype(str).apply(self._normalize_id))
        event_ids = set(self.events_df['event_id'].astype(str).apply(self._normalize_id))
        
        # Check overlap
        overlap = train_events.intersection(event_ids)
        overlap_pct = len(overlap) / len(train_events) * 100 if train_events else 0.0
        
        if self.verbose:
            print(f"\nData integration check:")
            print(f"  Training events: {len(train_events)}")
            print(f"  Events dataset: {len(event_ids)}")
            print(f"  Overlap: {len(overlap)} events ({overlap_pct:.1f}%)")
            
            # Sample missing events
            missing = list(train_events - overlap)[:5]
            if missing:
                print(f"  Sample missing events: {missing}")
        
        return overlap_pct
    
    def _debug_id_matching(self, user_interactions, relevant_event_ids):
        """
        Diagnose ID matching issues between interactions and filtered events.
        
        Parameters:
        -----------
        user_interactions : pandas.DataFrame
            DataFrame with user-event interactions
        relevant_event_ids : set
            Set of event IDs after filtering
        """
        print("\nDEBUG: ID Matching")

        # Sample events from interactions and relevant IDs
        sample_interactions = user_interactions['event'].astype(str).sample(
            min(5, len(user_interactions))).tolist()
        sample_relevant = list(relevant_event_ids)[:5]

        print(f"Sample interaction IDs: {sample_interactions}")
        print(f"Sample filtered event IDs: {sample_relevant}")

        # Check for exact matches
        matches = [id for id in sample_interactions if id in relevant_event_ids]
        print(f"Direct matches: {matches}")

        # Check for matches after normalization
        normalized_interactions = [self._normalize_id(id) for id in sample_interactions]
        normalized_relevant = [self._normalize_id(id) for id in sample_relevant]
        norm_matches = [i for i, id in enumerate(normalized_interactions)
                      if id in set(normalized_relevant)]
        print(f"Normalized matches: {[sample_interactions[i] for i in norm_matches if i < len(sample_interactions)]}")

        # Check for numeric conversion
        try:
            num_interactions = [str(int(id)) for id in sample_interactions if id.isdigit()]
            num_matches = [id for id in num_interactions if id in relevant_event_ids]
            print(f"Numeric conversion matches: {num_matches}")
        except:
            print("Error in numeric conversion")
    
    def _extract_user_yes_history(self, merged_train_df):
        """Extract events that users marked as 'yes' for temporal component using already merged data."""
        # Filter for interested=1 events from the merged training dataframe
        yes_events = merged_train_df[merged_train_df['interested'] == 1].copy()
        
        if self.verbose:
            print("\nExtracting user 'yes' history from merged data")
            print(f"Found {len(yes_events)} positive ('yes') events from {yes_events['user'].nunique()} users")
            
            # Check if merged data contains required columns
            required_cols = ['user', 'event', 'start_time', 'city', 'country']
            missing_cols = [col for col in required_cols if col not in yes_events.columns]
            if missing_cols:
                print(f"WARNING: Missing required columns in merged data: {missing_cols}")
            else:
                print("All required columns present in merged data")

        # Group by user and collect their yes events
        user_yes_events = {}
        for user_id, group in yes_events.groupby('user'):
            user_yes_events[user_id] = group

        return user_yes_events

    def generate_features(self, user_event_pairs):
        """Generate component score features for user-event pairs."""
        features = []
        feature_names = ['social_score', 'overlap_score', 'temporal_score', 'demographics_score']

        # Progress bar for user feedback
        if self.verbose:
            print(f"Generating features for {len(user_event_pairs)} user-event pairs...")

        for i, row in user_event_pairs.iterrows():
            if self.verbose and i % 1000 == 0:
                print(f"Processing pair {i}/{len(user_event_pairs)}")

            user_id = row['user']
            event_id = str(row['event'])

            # Compute component scores
            feature_vector = {}

            # Social score
            if self.user_graph is not None and event_id in self.event_attendees:
                # Enhanced social score computation with proper local optimization parameters
                social_scores, _ = compute_social_scores_for_events(
                    self.user_graph,
                    user_id,              # user_id is already passed as second positional argument
                    {event_id: self.event_attendees[event_id]},
                    algorithm="katz",
                    local=True,           # Enable local optimization
                    max_depth=4,          # Increase max depth for better path coverage
                    threshold=1e-6        # Use smaller threshold to reduce pruning
                    # Beta will be optimized automatically by the Katz algorithm
                )
                feature_vector['social_score'] = social_scores.get(event_id, 0.0)
            else:
                feature_vector['social_score'] = 0.0

            # Interest overlap score
            if user_id in self.user_interest_profiles:
                # Get event data for scoring
                event_data = self._get_event_data(event_id)
                
                # Create dataframe with the event's data
                event_df = pd.DataFrame([event_data])
                
                # Get the stem columns that exist in the events dataframe
                stem_cols = [f"c_{i}" for i in range(1, 101) if f"c_{i}" in self.events_df.columns]
                if 'c_other' in self.events_df.columns:
                    stem_cols.append('c_other')
                
                # Ensure all required stem columns are present with exact same names
                for col in stem_cols:
                    if col not in event_df.columns:
                        event_df[col] = 0.0
                
                # Ensure event_id is in string format
                event_df['event_id'] = event_df['event_id'].astype(str)
                
                # Create parameters with same settings as used for building profiles
                params = InterestParams(decay_half_life_days=30.0, weighting="tfidf")
                
                # Debug output for interest score computation
                if self.verbose and i % 1000 == 0:
                    verbose_compute = True
                    print(f"\nComputing interest score for user {user_id}, event {event_id}:")
                    print(f"User has profile: {user_id in self.user_interest_profiles}")
                    print(f"Event columns: {list(event_df.columns)[:10]}...")
                    print(f"Stem columns available: {len([c for c in stem_cols if c in event_df.columns])}/{len(stem_cols)}")
                    print(f"User profile vector length: {len(self.user_interest_profiles[user_id])}")
                else:
                    verbose_compute = False
                
                try:
                    # Compute overlap scores with detailed error handling
                    overlap_scores = compute_interest_scores(
                        user_id,
                        self.user_interest_profiles,
                        event_df,
                        params,
                        verbose=verbose_compute
                    )
                    
                    score = overlap_scores.get(event_id, 0.0)
                    feature_vector['overlap_score'] = score
                    
                    # Debug output for first few non-zero scores
                    if self.verbose and score > 0 and i < 10:
                        print(f"Found non-zero interest score: {score:.6f} for user {user_id}, event {event_id}")
                except Exception as e:
                    if self.verbose:
                        print(f"Error computing interest score for user {user_id}, event {event_id}: {e}")
                    feature_vector['overlap_score'] = 0.0
            else:
                if self.verbose and i % 1000 == 0:
                    print(f"User {user_id} has no interest profile")
                feature_vector['overlap_score'] = 0.0

            # Temporal compatibility score
            if user_id in self.user_yes_history:
                past_yes = self.user_yes_history[user_id].to_dict('records')
                candidate_event = [self._get_event_data(event_id)]
                temporal_scores = time_compat_scores(user_id, past_yes, candidate_event)
                feature_vector['temporal_score'] = temporal_scores.get(event_id, 0.0)
            else:
                feature_vector['temporal_score'] = 0.0

            # Demographics score
            feature_vector['demographics_score'] = score_user_event(
                user_id,
                event_id,
                self.user_demographics,
                self.event_demographics,
                self.languages,
                w_age=0.5,
                w_lang=0.5
            )

            features.append(feature_vector)

        # Convert to DataFrame
        features_df = pd.DataFrame(features)

        # Ensure all feature columns are present (handle missing values)
        for feature in feature_names:
            if feature not in features_df.columns:
                features_df[feature] = 0.0
            else:
                # Updated to fix pandas FutureWarning about inplace=True
                features_df[feature] = features_df[feature].fillna(0.0)

        return features_df[feature_names]

    def _get_event_data(self, event_id):
        """Retrieve event data for a specific event ID using merged data where available."""
        event_id_str = str(event_id)
        
        # Try to find the event in the events dataframe
        try:
            # Direct string match on event_id - more reliable with consistent types
            event_row = self.events_df[self.events_df['event_id'].astype(str) == event_id_str]
            
            if event_row.empty and self.verbose:
                print(f"Event {event_id_str} not found in events dataframe")
        except Exception as e:
            if self.verbose:
                print(f"Error in event lookup: {e}")
            event_row = pd.DataFrame()

        if event_row.empty:
            # Return a default structure if event not found
            return {
                'event_id': event_id_str,
                'start_time': '2023-01-01T00:00:00Z',
                'city': 'Unknown',
                'country': 'Unknown',
                'event': event_id_str  # For temporal compatibility component
            }
        else:
            # Return the actual event data
            row = event_row.iloc[0]
            event_data = {
                'event_id': event_id_str,
                'start_time': row.get('start_time', '2023-01-01T00:00:00Z'),
                'city': row.get('city', 'Unknown'),
                'country': row.get('country', 'Unknown'),
                'event': event_id_str,  # For temporal compatibility component
            }

            # Get the actual stem columns that exist in the events dataframe
            stem_cols = [f"c_{i}" for i in range(1, 101) if f"c_{i}" in self.events_df.columns]
            
            # Include stem columns
            for col in stem_cols:
                if col in row:
                    event_data[col] = row[col]
                else:
                    # Initialize with 0 if missing
                    event_data[col] = 0

            # Include c_other if it exists in the events dataframe
            if 'c_other' in self.events_df.columns:
                event_data['c_other'] = row.get('c_other', 0)

            # Debug stem column data
            if self.verbose and random.random() < 0.01:  # Sample 1% of events for debugging
                nonzero_stems = {col: val for col, val in event_data.items() 
                                if col.startswith('c_') and val > 0}
                if nonzero_stems:
                    print(f"Event {event_id_str} has {len(nonzero_stems)} non-zero stem values")
                    sample_stems = list(nonzero_stems.items())[:3]
                    print(f"Sample stems: {sample_stems}")

            return event_data

    def prepare_training_data(self, negative_ratio=1.0, max_users=None):
        """Prepare training data with negative sampling and temporal/geo filtering using the merged dataframe."""
        # Use the merged_train_df that already has event data joined
        if not hasattr(self, 'merged_train_df') or self.merged_train_df.empty:
            if self.verbose:
                print("WARNING: Merged training dataframe not available. Reload data with load_and_precompute().")
            return pd.DataFrame()
            
        # Make a copy to avoid modifying the original
        train_df = self.merged_train_df.copy()

        # For testing/debugging, limit to a subset of users
        if max_users is not None:
            # Find users with the most interactions to increase chances of good examples
            user_counts = train_df['user'].value_counts()
            top_users = user_counts.nlargest(min(max_users * 2, len(user_counts))).index.tolist()
            
            # Select from top users with non-random choice to ensure consistency
            selected_users = top_users[:max_users]
            train_df = train_df[train_df['user'].isin(selected_users)]
            
            if self.verbose:
                print(f"Limited to {max_users} users with most interactions for better training")
                for user_id in selected_users:
                    print(f"  User {user_id}: {user_counts[user_id]} interactions")

        # First, filter events for each user to create a realistic candidate set
        filtered_training_pairs = []
        processed_pairs = 0
        
        # Track performance improvement
        total_filtering_time = 0

        if self.verbose:
            print(f"Filtering events for {train_df['user'].nunique()} unique users...")

        # Process users with the most interactions first to increase chances of finding valid pairs
        user_interaction_counts = train_df.groupby('user').size().sort_values(ascending=False)
        
        for user_id in user_interaction_counts.index:
            if user_id not in train_df['user'].values:
                continue  # Skip if user somehow not in filtered train_df
                
            if self.verbose:
                print(f"\n--- Processing user {user_id} ---")

            # Get the actual user-event interactions for this user
            user_interactions = train_df[train_df['user'] == user_id]

            if self.verbose:
                print(f"User has {len(user_interactions)} interactions in training data")

            # Use optimized in-memory filtering to get relevant events for this user
            filter_start_time = time.time()
            relevant_event_ids = self._get_relevant_event_ids_for_user(user_id)
            filter_time = time.time() - filter_start_time
            total_filtering_time += filter_time

            if relevant_event_ids:
                if self.verbose:
                    print(f"Found {len(relevant_event_ids)} filtered events for user")
                    print(f"Filtering time: {filter_time:.2f} seconds")
                
                # Try both event_id and event columns to improve matching
                user_event_ids_in_relevant = user_interactions['event_id'].astype(str).isin(relevant_event_ids)
                user_events_in_relevant = user_interactions['event'].astype(str).isin(relevant_event_ids)
                
                # Combine matches from either column
                combined_mask = user_event_ids_in_relevant | user_events_in_relevant
                
                valid_interactions = user_interactions[combined_mask]

                if not valid_interactions.empty:
                    filtered_training_pairs.append(valid_interactions)
                    processed_pairs += len(valid_interactions)
                    if self.verbose:
                        print(f"Added {len(valid_interactions)} valid interactions")
                        print(f"Match rate: {len(valid_interactions)}/{len(user_interactions)} = {len(valid_interactions)/len(user_interactions):.1%}")
                else:
                    # If no matches, debug the ID mismatches
                    if self.verbose:
                        print("No valid interactions found after filtering")
                        # Debug first few interactions to see why they didn't match
                        self._debug_id_matching(user_interactions.head(min(3, len(user_interactions))), relevant_event_ids)
            else:
                if self.verbose:
                    print("No events found after filtering.")

            if self.verbose and processed_pairs > 0:
                print(f"Processed {processed_pairs} user-event pairs so far...")
                
            # Break early if we've found enough training samples (for debugging runs)
            if max_users is not None and processed_pairs >= 3 * max_users:
                if self.verbose:
                    print(f"Found {processed_pairs} samples (enough for debugging), stopping user processing.")
                break

        if filtered_training_pairs:
            training_samples = pd.concat(filtered_training_pairs)
            if self.verbose:
                print(f"\nFiltered down to {len(training_samples)} user-event pairs")
                print(f"Total filtering time: {total_filtering_time:.2f} seconds")
                
                # Check balance of positive/negative examples
                positive_count = (training_samples['interested'] == 1).sum()
                negative_count = (training_samples['interested'] == 0).sum()
                print(f"Class balance: {positive_count} positive, {negative_count} negative")
        else:
            if self.verbose:
                print("\nNo valid user-event pairs found after filtering!")
                print("WARNING: This will prevent model training.")
                print("Possible causes:")
                print("1. Filtering is too restrictive")
                print("2. Event ID formats don't match between datasets")
                print("3. Users selected don't have matching events")
            
            # For debugging, try with a minimal sample
            if max_users is not None and self.verbose:
                print("\nAttempting to create a minimal training set for debugging...")
                # Get a few interactions without filtering
                sample_rows = train_df.sample(min(5, len(train_df)))
                training_samples = sample_rows
                print(f"Created minimal sample with {len(training_samples)} rows")
            else:
                # Create an empty dataframe with the right columns to avoid errors
                training_samples = pd.DataFrame(columns=train_df.columns)

        # Now apply negative sampling
        if not training_samples.empty:
            positive_samples = training_samples[training_samples['interested'] == 1]
            potential_negatives = training_samples[training_samples['interested'] == 0]

            n_positives = len(positive_samples)
            n_negatives = int(n_positives * negative_ratio)

            if self.verbose:
                print(f"Found {n_positives} positive samples and {len(potential_negatives)} potential negatives")

            # Make sure we have at least one of each class
            if n_positives == 0 and len(training_samples) > 0:
                if self.verbose:
                    print("WARNING: No positive samples found, using one row as positive for debugging")
                positive_samples = training_samples.iloc[[0]].copy()
                positive_samples['interested'] = 1
                n_positives = 1
                n_negatives = int(n_positives * negative_ratio)
                
            if len(potential_negatives) == 0 and len(training_samples) > 1:
                if self.verbose:
                    print("WARNING: No negative samples found, using one row as negative for debugging")
                potential_negatives = training_samples.iloc[[1]].copy()
                potential_negatives['interested'] = 0

            # Get negative samples
            if len(potential_negatives) >= n_negatives and n_negatives > 0:
                negative_samples = potential_negatives.sample(n=n_negatives, random_state=42)
            else:
                negative_samples = potential_negatives

            # Combine and shuffle
            if not positive_samples.empty and not negative_samples.empty:
                final_training_samples = pd.concat([positive_samples, negative_samples])
                final_training_samples = final_training_samples.sample(frac=1, random_state=42)
            elif not positive_samples.empty:
                final_training_samples = positive_samples
            elif not negative_samples.empty:
                final_training_samples = negative_samples
            else:
                final_training_samples = training_samples

            if self.verbose:
                pos_count = (final_training_samples['interested'] == 1).sum()
                neg_count = (final_training_samples['interested'] == 0).sum()
                print(f"Final training set: {len(final_training_samples)} samples "
                      f"({pos_count} positive, {neg_count} negative)")
        else:
            final_training_samples = training_samples

        return final_training_samples

    def train(self, validation_split=0.2, max_users=1):
        """Train the logistic regression model."""
        if self.verbose:
            print("Preparing training data...")

        # Prepare training data with limited users for faster debugging
        training_samples = self.prepare_training_data(max_users=max_users)

        # Add a check for empty training set
        if len(training_samples) == 0:
            print("No training samples found after filtering!")
            return 0.0, 0.0

        # Generate features
        X = self.generate_features(training_samples)
        y = training_samples['interested']

        # Split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )

        if self.verbose:
            print(f"Training on {len(X_train)} samples")
            print(f"Validating on {len(X_val)} samples")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Train model
        self.model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            C=1.0  # L2 regularization
        )

        if self.verbose:
            print("Training logistic regression model...")

        self.model.fit(X_train_scaled, y_train)

        # Evaluate on validation set
        val_pred_proba = self.model.predict_proba(X_val_scaled)[:, 1]
        val_auc = roc_auc_score(y_val, val_pred_proba)
        val_pr = average_precision_score(y_val, val_pred_proba)

        if self.verbose:
            print(f"Validation AUC: {val_auc:.4f}")
            print(f"Validation PR-AUC: {val_pr:.4f}")

            # Print feature weights
            print("\nFeature weights:")
            for feature, weight in zip(X.columns, self.model.coef_[0]):
                print(f"  {feature}: {weight:.4f}")

        return val_auc, val_pr

    def predict(self, test_data=None, max_users=None):
        """
        Generate predictions for test data with filtering.

        Parameters:
        -----------
        test_data : pandas.DataFrame, optional
            Test data to use (if None, loads from self.test_file)
        max_users : int, optional
            Maximum number of users to process (for debugging)

        Returns:
        --------
        pandas.DataFrame
            DataFrame with predictions
        """
        if test_data is None:
            test_data = pd.read_csv(self.test_file)
        
        # Merge test data with events data, just like we did with training data
        if self.verbose:
            print("\nMerging test data with event details...")
        
        # Ensure event IDs are strings for consistent matching
        test_data['event'] = test_data['event'].astype(str)
        self.events_df['event_id'] = self.events_df['event_id'].astype(str)
        
        # Merge test.csv with events.csv
        merged_test_df = test_data.merge(
            self.events_df,
            left_on='event',
            right_on='event_id',
            how='inner'  # Only keep matches
        )
        
        if self.verbose:
            print(f"Merged {len(merged_test_df)} records from {len(test_data)} test records")
            print(f"Match rate: {len(merged_test_df)/len(test_data)*100:.1f}%")
            
            # Check if merge was successful
            if len(merged_test_df) == 0:
                print("WARNING: No matches found after merging test data. Check if event IDs match correctly.")
                return pd.DataFrame(columns=['user', 'event', 'predicted_probability'])

        # Limit users for debugging if requested
        if max_users is not None:
            unique_users = merged_test_df['user'].unique()
            if len(unique_users) > max_users:
                selected_users = np.random.choice(unique_users, max_users, replace=False)
                merged_test_df = merged_test_df[merged_test_df['user'].isin(selected_users)]
                if self.verbose:
                    print(f"Limited test data to {max_users} users for debugging")

        # Filter test data just like training data
        filtered_test_pairs = []
        total_filtering_time = 0
        total_users = len(merged_test_df['user'].unique())

        if self.verbose:
            print(f"Filtering test data for {total_users} users...")

        for i, user_id in enumerate(merged_test_df['user'].unique()):
            if self.verbose and i % 50 == 0:
                print(f"Processing user {i + 1}/{total_users}...")

            # Get user test pairs
            user_test_pairs = merged_test_df[merged_test_df['user'] == user_id]

            # Use optimized in-memory filtering
            filter_start_time = time.time()
            relevant_event_ids = self._get_relevant_event_ids_for_user(user_id)
            filter_time = time.time() - filter_start_time
            total_filtering_time += filter_time

            if relevant_event_ids:
                # Filter test pairs directly with consistent event_id strings
                valid_pairs = user_test_pairs[
                    user_test_pairs['event_id'].astype(str).isin(relevant_event_ids)
                ]

                if not valid_pairs.empty:
                    filtered_test_pairs.append(valid_pairs)

                    if self.verbose and i % 50 == 0:
                        print(f"  Found {len(valid_pairs)} valid test pairs for user {user_id}")
                        print(f"  Filtering time: {filter_time:.2f} seconds")

        # Concatenate results, handling empty list case
        if filtered_test_pairs:
            filtered_test_data = pd.concat(filtered_test_pairs)
            if self.verbose:
                print(f"Filtered test data contains {len(filtered_test_data)} user-event pairs")
                print(f"Total filtering time: {total_filtering_time:.2f} seconds")
        else:
            if self.verbose:
                print("No valid test pairs found after filtering!")
            filtered_test_data = pd.DataFrame(columns=merged_test_df.columns)
            return pd.DataFrame(columns=['user', 'event', 'predicted_probability'])

        # Generate features and predict
        X_test = self.generate_features(filtered_test_data)
        X_test_scaled = self.scaler.transform(X_test)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]

        # Create output DataFrame
        output = pd.DataFrame({
            'user': filtered_test_data['user'],
            'event': filtered_test_data['event'],
            'predicted_probability': y_pred_proba
        })

        return output

    def save_model(self, filename):
        """Save the trained model and scaler."""
        with open(filename, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler
            }, f)

    def load_model(self, filename):
        """Load a saved model and scaler."""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']


def main():
    # Initialize the baseline
    base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
    baseline = LogisticBaseline(base_path)

    # Number of users for debugging (use a small number for faster runs)
    max_users = 10

    # Load and pre-compute data
    baseline.load_and_precompute()

    # Train the model with limited users for faster debugging
    val_auc, val_pr = baseline.train(max_users=max_users)

    # Save the model if training was successful
    if val_auc > 0:
        baseline.save_model("logistic_baseline_model.pkl")

        # Generate predictions for test set with the same user limit
        predictions = baseline.predict(max_users=max_users)
        predictions.to_csv("test_predictions.csv", index=False)

        print("\nPrediction pipeline completed successfully!")
    else:
        print("\nTraining failed - no valid training samples found.")
        print("Please fix the event ID matching issue before proceeding.")


if __name__ == "__main__":
    main()