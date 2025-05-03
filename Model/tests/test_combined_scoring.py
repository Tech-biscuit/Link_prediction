import unittest
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime
import time

# Add the parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from Model.event_ranker import compute_social_scores_for_events, compute_interest_scores_for_events, \
    compute_temporal_scores_for_events, compute_demographic_scores_for_events, combine_scores, recommend_events

class TestCombinedScoring(unittest.TestCase):
    """Test cases for the combined scoring event ranker."""

    def setUp(self):
        # Set up paths for test data (using the actual dataset)
        self.base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
        self.users_file = f"{self.base_path}users.csv"
        self.events_file = f"{self.base_path}events.csv"
        self.graph_file = f"{self.base_path}user_graph.gpickle"
        self.event_attendees_file = f"{self.base_path}event_attendees.csv"
        self.train_file = f"{self.base_path}train.csv"
        
        # Check that files exist
        self.assertTrue(os.path.exists(self.users_file), "Users file not found")
        self.assertTrue(os.path.exists(self.events_file), "Events file not found")
        self.assertTrue(os.path.exists(self.graph_file), "Graph file not found")
        self.assertTrue(os.path.exists(self.event_attendees_file), "Event attendees file not found")
        self.assertTrue(os.path.exists(self.train_file), "Train file not found")

    def test_recommend_events_pipeline(self):
        """Test the full recommendation pipeline with combined scoring."""
        print("\n===== Testing Full Recommendation Pipeline =====")
        
        # Use a specific user for consistent testing
        user_id = 3464841089  # Replace with a real user ID that exists in your dataset
        
        # Time the full pipeline
        start_time = time.time()
        
        try:
            # Run the recommendation pipeline
            recommendations, score_details = recommend_events(
                user_id,
                self.users_file,
                self.events_file,
                self.graph_file,
                self.event_attendees_file,
                self.train_file,
                yes_weight=1.0,          # Weight for confirmed attendees
                maybe_weight=0.3,        # Weight for maybe attendees
                top_n=5,                 # Limit to 5 top recommendations for tests
                geo_filter=True,         # Apply geographic filtering
                city_match_only=False,   # Don't restrict to exact city match
                algorithm="katz",        # Use Katz algorithm
                w_social=0.4,            # Weight for social score component
                w_interest=0.3,          # Weight for interest score component
                w_temporal=0.2,          # Weight for temporal score component
                w_demographic=0.1,       # Weight for demographic score component
                max_depth=3,             # Maximum path length for Katz
                threshold=1e-5           # Minimum contribution threshold for Katz
            )
            
            # Basic validation: We got recommendations back
            self.assertIsInstance(recommendations, pd.DataFrame, "Recommendations should be a DataFrame")
            self.assertIsInstance(score_details, dict, "Score details should be a dictionary")
            
            # Check if we got any recommendations
            if not recommendations.empty:
                # Check if we have all component scores
                self.assertIn('combined_score', recommendations.columns, "Combined score column missing")
                self.assertIn('social_score', recommendations.columns, "Social score column missing")
                self.assertIn('interest_score', recommendations.columns, "Interest score column missing")
                self.assertIn('temporal_score', recommendations.columns, "Temporal score column missing")
                self.assertIn('demographic_score', recommendations.columns, "Demographic score column missing")
                
                # Check sorting - should be in descending order by combined score
                self.assertTrue(recommendations['combined_score'].is_monotonic_decreasing, 
                                "Recommendations not sorted by combined score")
                
                # Verify combined score calculations
                w_social, w_interest, w_temporal, w_demographic = 0.4, 0.3, 0.2, 0.1
                total_weight = w_social + w_interest + w_temporal + w_demographic
                
                # Normalize weights if needed
                if total_weight != 1.0:
                    norm_factor = 1.0 / total_weight
                    w_social *= norm_factor
                    w_interest *= norm_factor
                    w_temporal *= norm_factor
                    w_demographic *= norm_factor
                
                # Check for a random row
                random_row = recommendations.iloc[0]
                expected_combined = (w_social * random_row['social_score'] +
                                    w_interest * random_row['interest_score'] +
                                    w_temporal * random_row['temporal_score'] +
                                    w_demographic * random_row['demographic_score'])
                
                # Allow some floating point precision difference
                self.assertAlmostEqual(random_row['combined_score'], expected_combined, places=5,
                                        msg="Combined score calculation mismatch")
                
            end_time = time.time()
            print(f"Full recommendation pipeline completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            self.fail(f"Exception occurred: {e}")

    def test_combine_scores(self):
        """Test the score combination function."""
        print("\n===== Testing Score Combination =====")
        
        # Create dummy scores for testing
        social_scores = {'event1': 0.8, 'event2': 0.6, 'event3': 0.4, 'event4': 0.0}
        interest_scores = {'event1': 0.3, 'event2': 0.7, 'event3': 0.2, 'event4': 0.5}
        temporal_scores = {'event1': 0.5, 'event2': 0.4, 'event3': 0.9, 'event4': 0.2}
        demographic_scores = {'event1': 0.4, 'event2': 0.3, 'event3': 0.6, 'event4': 0.8}
        
        # Component weights
        w_social = 0.4
        w_interest = 0.3
        w_temporal = 0.2
        w_demographic = 0.1
        
        # Combine scores
        combined_scores, score_details = combine_scores(
            social_scores, interest_scores, temporal_scores, demographic_scores,
            w_social=w_social, w_interest=w_interest, 
            w_temporal=w_temporal, w_demographic=w_demographic
        )
        
        # Calculate expected combined scores manually
        expected_event1 = w_social * 0.8 + w_interest * 0.3 + w_temporal * 0.5 + w_demographic * 0.4
        expected_event2 = w_social * 0.6 + w_interest * 0.7 + w_temporal * 0.4 + w_demographic * 0.3
        
        # Assert that the combined scores match expected values
        self.assertAlmostEqual(combined_scores['event1'], expected_event1, places=5)
        self.assertAlmostEqual(combined_scores['event2'], expected_event2, places=5)
        
        # Check that details contain all component scores
        self.assertEqual(score_details['event1']['social_score'], 0.8)
        self.assertEqual(score_details['event1']['interest_score'], 0.3)
        self.assertEqual(score_details['event1']['temporal_score'], 0.5)
        self.assertEqual(score_details['event1']['demographic_score'], 0.4)
        
        # Test with a min_score_threshold that excludes some events
        combined_scores_threshold, _ = combine_scores(
            social_scores, interest_scores, temporal_scores, demographic_scores,
            w_social=w_social, w_interest=w_interest, 
            w_temporal=w_temporal, w_demographic=w_demographic,
            min_score_threshold=0.5  # Event 4 should be excluded
        )
        
        # Event4 should be excluded due to low combined score
        event4_score = w_social * 0.0 + w_interest * 0.5 + w_temporal * 0.2 + w_demographic * 0.8
        if event4_score < 0.5:
            self.assertNotIn('event4', combined_scores_threshold, 
                             "Event4 should be excluded due to low score")
        
        print("Score combination test completed successfully")


if __name__ == "__main__":
    unittest.main()