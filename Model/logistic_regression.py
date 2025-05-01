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

# Add Model directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your existing modules
from demographics_module import load_user_demographics, build_event_profiles, score_user_event, \
    compute_demographics_scores
from interest_overlap import build_user_profiles, compute_interest_scores, InterestParams
from temporal_geo_filter import filter_events_for_user
from temporal_overlap import time_compat_scores
from social_event_ranker import extract_attendee_lists, compute_social_scores_for_events
from link_prediction import get_link_predictor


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

        # Model
        self.model = None
        self.scaler = StandardScaler()

    def load_and_precompute(self):
        """Load all required data and pre-compute component inputs."""
        if self.verbose:
            print("Loading and pre-computing data...")

        # Load user graph
        with open(self.graph_file, 'rb') as f:
            self.user_graph = pickle.load(f)

        # Load events dataframe
        self.events_df = pd.read_csv(self.events_file)

        # Load train dataframe
        train_df = pd.read_csv(self.train_file)

        # Load user demographics
        self.user_demographics, self.languages = load_user_demographics(self.users_file)

        # Build user interest profiles
        params = InterestParams(decay_half_life_days=30.0, weighting="tfidf")
        self.user_interest_profiles = build_user_profiles(train_df, self.events_df, params)

        # Instead of processing ALL events, only process those that appear in train/test
        train_test_events = set(train_df['event'].astype(str))
        test_df = pd.read_csv(self.test_file)
        train_test_events.update(test_df['event'].astype(str))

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

        # Extract user 'yes' history for temporal component
        self.user_yes_history = self._extract_user_yes_history(train_df)

        if self.verbose:
            print("Pre-computation completed successfully")

    def _extract_user_yes_history(self, train_df):
        """Extract events that users marked as 'yes' for temporal component."""
        yes_events = train_df[train_df['interested'] == 1].copy()

        # Convert types to string to ensure they match (this fixes the error)
        yes_events['event'] = yes_events['event'].astype(str)
        event_data = self.events_df[['event_id', 'start_time', 'city', 'country']].copy()
        event_data['event_id'] = event_data['event_id'].astype(str)

        # Merge with events to get full event data
        yes_events = yes_events.merge(
            event_data,
            left_on='event',
            right_on='event_id',
            how='left'
        )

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
            if event_id in self.event_attendees:
                social_scores, _ = compute_social_scores_for_events(
                    self.user_graph,
                    user_id,
                    {event_id: self.event_attendees[event_id]},
                    algorithm="katz"
                )
                feature_vector['social_score'] = social_scores.get(event_id, 0.0)
            else:
                feature_vector['social_score'] = 0.0

            # Interest overlap score
            if user_id in self.user_interest_profiles:
                # Get event data for scoring
                event_data = self._get_event_data(event_id)
                event_df = pd.DataFrame([event_data])

                # Ensure stem columns are present
                stem_cols = [f"c_{i}" for i in range(1, 101)]
                for col in stem_cols:
                    if col not in event_df.columns:
                        event_df[col] = 0

                # Add c_other if present in events_df
                if 'c_other' in self.events_df.columns and 'c_other' not in event_df.columns:
                    event_df['c_other'] = 0

                overlap_scores = compute_interest_scores(
                    user_id,
                    self.user_interest_profiles,
                    event_df,
                    InterestParams()
                )
                feature_vector['overlap_score'] = overlap_scores.get(event_id, 0.0)
            else:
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
                features_df[feature].fillna(0.0, inplace=True)

        return features_df[feature_names]

    def _get_event_data(self, event_id):
        """Retrieve event data for a specific event ID."""
        # Convert event_id to int for lookup
        try:
            event_id_int = int(event_id)
        except ValueError:
            # Return default structure if conversion fails
            return {
                'event_id': event_id,
                'start_time': '2023-01-01T00:00:00Z',
                'city': 'Unknown',
                'country': 'Unknown'
            }

        # Look up the event in the events dataframe
        event_row = self.events_df[self.events_df['event_id'] == event_id_int]

        if event_row.empty:
            # Return a default structure if event not found
            return {
                'event_id': event_id,
                'start_time': '2023-01-01T00:00:00Z',
                'city': 'Unknown',
                'country': 'Unknown'
            }
        else:
            # Return the actual event data
            row = event_row.iloc[0]
            event_data = {
                'event_id': str(event_id),
                'start_time': row.get('start_time', '2023-01-01T00:00:00Z'),
                'city': row.get('city', 'Unknown'),
                'country': row.get('country', 'Unknown'),
                'event': event_id,  # For temporal compatibility component
            }

            # Include stem columns if they exist
            stem_cols = [f"c_{i}" for i in range(1, 101)]
            for col in stem_cols:
                if col in row:
                    event_data[col] = row[col]

            # Include c_other if it exists
            if 'c_other' in row:
                event_data['c_other'] = row['c_other']

            return event_data

    # Add this filtering step to logistic_baseline.py

    def prepare_training_data(self, negative_ratio=1.0, max_users=None):
        """Prepare training data with negative sampling and temporal/geo filtering."""
        train_df = pd.read_csv(self.train_file)

        # For testing/debugging, limit to a subset of users
        if max_users is not None:
            unique_users = train_df['user'].unique()
            if len(unique_users) > max_users:
                selected_users = np.random.choice(unique_users, max_users, replace=False)
                train_df = train_df[train_df['user'].isin(selected_users)]

        # First, filter events for each user to create a realistic candidate set
        filtered_training_pairs = []

        if self.verbose:
            print(f"Filtering events for {train_df['user'].nunique()} unique users...")

        for user_id in train_df['user'].unique():
            if self.verbose and len(filtered_training_pairs) % 1000 == 0:
                print(f"Processed {len(filtered_training_pairs)} user-event pairs...")

            # Apply temporal and geographic filtering for this user
            filtered_events = filter_events_for_user(
                user_id,
                self.users_file,
                self.events_file,
                geo_filter=True,
                city_match_only=False
            )

            if not filtered_events.empty:
                # Get the actual user-event interactions for this user
                user_interactions = train_df[train_df['user'] == user_id]

                # Only keep interactions where the event is in the filtered set
                filtered_event_ids = set(filtered_events['event_id'].astype(str))
                valid_interactions = user_interactions[
                    user_interactions['event'].astype(str).isin(filtered_event_ids)
                ]

                filtered_training_pairs.append(valid_interactions)

        if filtered_training_pairs:
            training_samples = pd.concat(filtered_training_pairs)
        else:
            training_samples = pd.DataFrame()

        if self.verbose:
            print(f"Filtered down to {len(training_samples)} user-event pairs")

        # Now apply negative sampling
        positive_samples = training_samples[training_samples['interested'] == 1]
        potential_negatives = training_samples[training_samples['interested'] == 0]

        # Rest of the negative sampling logic...
        n_positives = len(positive_samples)
        n_negatives = int(n_positives * negative_ratio)

        if len(potential_negatives) >= n_negatives:
            negative_samples = potential_negatives.sample(n=n_negatives, random_state=42)
        else:
            negative_samples = potential_negatives

        # Combine and shuffle
        final_training_samples = pd.concat([positive_samples, negative_samples])
        final_training_samples = final_training_samples.sample(frac=1, random_state=42)

        return final_training_samples

    def train(self, validation_split=0.2, max_users=None):
        """Train the logistic regression model."""
        if self.verbose:
            print("Preparing training data...")

        # Prepare training data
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

    def predict(self, test_data=None):
        """Generate predictions for test data with filtering."""
        if test_data is None:
            test_data = pd.read_csv(self.test_file)

        # Filter test data just like training data
        filtered_test_pairs = []
        for user_id in test_data['user'].unique():
            # Apply temporal and geographic filtering
            filtered_events = filter_events_for_user(
                user_id,
                self.users_file,
                self.events_file,
                geo_filter=True,
                city_match_only=False
            )

            if not filtered_events.empty:
                # Filter to only valid event pairs
                user_test_pairs = test_data[test_data['user'] == user_id]
                filtered_event_ids = set(filtered_events['event_id'].astype(str))
                valid_pairs = user_test_pairs[
                    user_test_pairs['event'].astype(str).isin(filtered_event_ids)
                ]
                filtered_test_pairs.append(valid_pairs)

        filtered_test_data = pd.concat(filtered_test_pairs) if filtered_test_pairs else pd.DataFrame()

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

    # Load and pre-compute data
    baseline.load_and_precompute()

    # Train the model (limit to 100 users for faster testing)
    val_auc, val_pr = baseline.train(max_users=100)

    # Save the model
    baseline.save_model("logistic_baseline_model.pkl")

    # Generate predictions for test set
    predictions = baseline.predict()
    predictions.to_csv("test_predictions.csv", index=False)

    print("\nPrediction pipeline completed successfully!")


if __name__ == "__main__":
    main()