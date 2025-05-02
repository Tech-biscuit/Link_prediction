#!/usr/bin/env python3
"""
Test script to verify the performance improvement of the in-memory filtering method
in social_event_ranker.py
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from unittest import TestCase, main

# Add the parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import both filtering functions
from temporal_geo_filter import filter_events_for_user
from social_event_ranker import filter_events_for_user_in_memory
import random

class SocialFilteringTest(TestCase):
    """Test case to compare performance between original and optimized filtering in social_event_ranker."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures once for all tests."""
        # Set the base path for data files
        cls.base_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
        cls.users_file = f"{cls.base_path}users.csv"
        cls.events_file = f"{cls.base_path}events.csv"
        
        # Load data for in-memory filtering
        print("\nLoading data for in-memory tests...")
        try:
            # Load users with meaningful columns
            cls.users_df = pd.read_csv(cls.users_file)
            # Convert joinedAt to datetime
            cls.users_df['joinedAt'] = pd.to_datetime(cls.users_df['joinedAt'], errors='coerce')
            # Normalize user locations for faster matching
            from temporal_geo_filter import normalize_location
            cls.users_df['normalized_location'] = cls.users_df['location'].apply(
                lambda loc: normalize_location(loc) if pd.notna(loc) else '')
            # Set user_id as index for faster lookups
            cls.users_df.set_index('user_id', inplace=True)
            
            # Load events
            cls.events_df = pd.read_csv(cls.events_file)
            # Convert start_time to datetime
            cls.events_df['start_time'] = pd.to_datetime(cls.events_df['start_time'], errors='coerce')
            # Drop rows with invalid dates
            cls.events_df = cls.events_df.dropna(subset=['start_time'])
            
            print(f"Loaded {len(cls.users_df)} users and {len(cls.events_df)} events")
            
            # Select sample users for testing
            all_users = list(cls.users_df.index)
            cls.sample_users = random.sample(all_users, min(5, len(all_users)))
            print(f"Selected {len(cls.sample_users)} users for testing")
            
        except Exception as e:
            print(f"Error loading data: {e}")
            cls.users_df = None
            cls.events_df = None
            cls.sample_users = []
    
    def test_social_filtering_performance(self):
        """
        Compare performance between original and optimized filtering in social_event_ranker.
        """
        # Skip test if data loading failed
        if self.users_df is None or self.events_df is None or not self.sample_users:
            self.skipTest("Data loading failed, skipping test")
            
        print("\n=== Performance Comparison: Original vs. Optimized Social Filtering ===")
        
        original_times = []
        optimized_times = []
        result_counts = {"original": [], "optimized": []}
        
        for i, user_id in enumerate(self.sample_users):
            print(f"\nTesting user {i+1}/{len(self.sample_users)} (ID: {user_id})...")
            
            # Test original filter_events_for_user method
            start_time = time.time()
            filtered_events = filter_events_for_user(
                user_id,
                self.users_file,
                self.events_file,
                geo_filter=True,
                city_match_only=False
            )
            original_time = time.time() - start_time
            original_times.append(original_time)
            original_count = len(filtered_events) if not filtered_events.empty else 0
            result_counts["original"].append(original_count)
            
            print(f"  Original method: {original_time:.4f} seconds, {original_count} events")
            
            # Test optimized in-memory filter method
            start_time = time.time()
            optimized_filtered = filter_events_for_user_in_memory(
                user_id,
                self.users_df,
                self.events_df,
                geo_filter=True,
                city_match_only=False,
                verbose=False
            )
            optimized_time = time.time() - start_time
            optimized_times.append(optimized_time)
            optimized_count = len(optimized_filtered) if not optimized_filtered.empty else 0
            result_counts["optimized"].append(optimized_count)
            
            print(f"  Optimized method: {optimized_time:.4f} seconds, {optimized_count} events")
            
            # Calculate speedup
            speedup = original_time / optimized_time if optimized_time > 0 else float('inf')
            print(f"  Speedup: {speedup:.2f}x")
            
            # Check if results match
            if original_count != optimized_count:
                print(f"  WARNING: Result counts differ ({original_count} vs {optimized_count})")
                
                # Analyze differences if they exist
                if not filtered_events.empty and not optimized_filtered.empty:
                    original_ids = set(filtered_events['event_id'].astype(str))
                    optimized_ids = set(optimized_filtered['event_id'].astype(str))
                    
                    common = len(original_ids.intersection(optimized_ids))
                    only_in_original = len(original_ids - optimized_ids)
                    only_in_optimized = len(optimized_ids - original_ids)
                    
                    print(f"  Common events: {common}")
                    print(f"  Only in original: {only_in_original}")
                    print(f"  Only in optimized: {only_in_optimized}")
        
        # Calculate and print overall statistics
        avg_original = sum(original_times) / len(original_times) if original_times else 0
        avg_optimized = sum(optimized_times) / len(optimized_times) if optimized_times else 0
        avg_speedup = avg_original / avg_optimized if avg_optimized > 0 else float('inf')
        
        original_count_avg = sum(result_counts["original"]) / len(result_counts["original"]) if result_counts["original"] else 0
        optimized_count_avg = sum(result_counts["optimized"]) / len(result_counts["optimized"]) if result_counts["optimized"] else 0
        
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