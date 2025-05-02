#!/usr/bin/env python3
"""
Test script to verify the performance improvement of the in-memory filtering method.
This script compares the performance of the original filter_events_for_user function
with the new in-memory filtering approach.
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from unittest import TestCase, main

# Add the parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import the required modules
from logistic_regression import LogisticBaseline
from temporal_geo_filter import filter_events_for_user, normalize_location


class FilteringPerformanceTest(TestCase):
    """Test case to compare performance between original and optimized filtering."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures once for all tests."""
        # Set the base path for data files
        cls.base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
        
        # Initialize the baseline model with verbose=False to reduce output
        cls.model = LogisticBaseline(cls.base_path, verbose=False)
        
        # Load and precompute data
        print("\nLoading and preprocessing data...")
        cls.model.load_and_precompute()
        
        # Get a sample of users to test
        cls.train_df = pd.read_csv(cls.model.train_file)
        cls.sample_users = np.random.choice(
            cls.train_df['user'].unique(), 
            min(10, len(cls.train_df['user'].unique())), 
            replace=False
        )
        
        print(f"Selected {len(cls.sample_users)} sample users for testing.")

    def test_filtering_comparison(self):
        """
        Compare performance between original filtering and optimized in-memory filtering.
        """
        print("\n=== Performance Comparison: Original vs. Optimized Filtering ===")
        
        original_times = []
        optimized_times = []
        result_counts = {"original": [], "optimized": []}
        
        for i, user_id in enumerate(self.sample_users):
            print(f"\nTesting user {i+1}/{len(self.sample_users)} (ID: {user_id})...")
            
            # Test original filter_events_for_user method
            start_time = time.time()
            filtered_events = filter_events_for_user(
                user_id,
                self.model.users_file,
                self.model.events_file,
                geo_filter=True,
                city_match_only=False
            )
            original_time = time.time() - start_time
            original_times.append(original_time)
            original_count = len(filtered_events) if not filtered_events.empty else 0
            result_counts["original"].append(original_count)
            
            print(f"  Original method: {original_time:.4f} seconds, {original_count} events")
            
            # Test optimized _get_relevant_event_ids_for_user method
            start_time = time.time()
            relevant_event_ids = self.model._get_relevant_event_ids_for_user(user_id)
            optimized_time = time.time() - start_time
            optimized_times.append(optimized_time)
            optimized_count = len(relevant_event_ids)
            result_counts["optimized"].append(optimized_count)
            
            print(f"  Optimized method: {optimized_time:.4f} seconds, {optimized_count} events")
            
            # Calculate speedup
            speedup = original_time / optimized_time if optimized_time > 0 else float('inf')
            print(f"  Speedup: {speedup:.2f}x")
            
            # Check if results are comparable (they may not match exactly due to different preprocessing)
            if abs(original_count - optimized_count) / max(1, original_count) > 0.2:
                print(f"  WARNING: Result counts differ significantly ({original_count} vs {optimized_count})")
                
                # Compare a sample of event IDs for debugging
                if original_count > 0 and optimized_count > 0:
                    original_sample = set(filtered_events['event_id'].astype(str))
                    intersection = original_sample.intersection(relevant_event_ids)
                    print(f"  Common events: {len(intersection)}")
                    print(f"  Original only: {len(original_sample - relevant_event_ids)}")
                    print(f"  Optimized only: {len(relevant_event_ids - original_sample)}")
        
        # Calculate and print overall statistics
        avg_original = sum(original_times) / len(original_times)
        avg_optimized = sum(optimized_times) / len(optimized_times)
        avg_speedup = avg_original / avg_optimized
        
        original_count_avg = sum(result_counts["original"]) / len(result_counts["original"])
        optimized_count_avg = sum(result_counts["optimized"]) / len(result_counts["optimized"])
        
        print("\n=== Overall Performance Results ===")
        print(f"Average time (original): {avg_original:.4f} seconds")
        print(f"Average time (optimized): {avg_optimized:.4f} seconds")
        print(f"Average speedup: {avg_speedup:.2f}x")
        print(f"Average event count (original): {original_count_avg:.1f}")
        print(f"Average event count (optimized): {optimized_count_avg:.1f}")
        
        # Assert the optimized method is faster
        self.assertLess(avg_optimized, avg_original, 
                         "Optimized method should be faster than original method")


if __name__ == "__main__":
    main()