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

        # Extract event attendees
        self.event_attendees = extract_attendee_lists(
            self.event_attendees_file,
            self.events_df  # Use all events for pre-computation
        )

        # Build event demographic profiles
        self.event_demographics = build_event_profiles(
            self.events_df,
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

        # Merge with events to get full event data
        yes_events = yes_events.merge(
            self.events_df[['event_id', 'start_time', 'city', 'country']],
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

    def prepare_training_data(self, negative_ratio=1.0):
        """Prepare training data with negative sampling."""
        train_df = pd.read_csv(self.train_file)

        # Get positive examples
        positive_samples = train_df[train_df['interested'] == 1]

        # Get negative examples (not interested or no click)
        potential_negatives = train_df[train_df['interested'] == 0]

        # Sample negatives
        n_positives = len(positive_samples)
        n_negatives = int(n_positives * negative_ratio)

        if len(potential_negatives) >= n_negatives:
            negative_samples = potential_negatives.sample(n=n_negatives, random_state=42)
        else:
            negative_samples = potential_negatives

        # Combine and shuffle
        training_samples = pd.concat([positive_samples, negative_samples])
        training_samples = training_samples.sample(frac=1, random_state=42)

        return training_samples

    def train(self, validation_split=0.2):
        """Train the logistic regression model."""
        if self.verbose:
            print("Preparing training data...")

        # Prepare training data
        training_samples = self.prepare_training_data()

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
        """Generate predictions for test data."""
        if test_data is None:
            test_data = pd.read_csv(self.test_file)

        # Generate features
        X_test = self.generate_features(test_data)
        X_test_scaled = self.scaler.transform(X_test)

        # Predict probabilities
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]

        # Create output DataFrame
        output = pd.DataFrame({
            'user': test_data['user'],
            'event': test_data['event'],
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

    # Train the model
    val_auc, val_pr = baseline.train()

    # Save the model
    baseline.save_model("logistic_baseline_model.pkl")

    # Generate predictions for test set
    predictions = baseline.predict()
    predictions.to_csv("test_predictions.csv", index=False)

    print("\nPrediction pipeline completed successfully!")


if __name__ == "__main__":
    main()