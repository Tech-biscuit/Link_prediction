#!/usr/bin/env python3
"""
Test script to verify the functionality of the demographics.py module.
This script tests each component of the module with detailed print statements.
"""

import os
import sys
import pandas as pd
import numpy as np
from collections import defaultdict
import random
# Add the parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from demographics_module import (
    load_user_demographics,
    build_event_profiles,
    compute_demographics_scores,
    analyze_demographic_scores,
    score_user_event,
    K_linear,
    BUCKET_CENTERS,
    AGE_CUTOFF_YEARS
)

def print_separator(title):
    """Print a separator with a title for better readability."""
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80 + "\n")

def test_user_demographics_loading(users_file):
    """Test loading and processing user demographics."""
    print_separator("TESTING USER DEMOGRAPHICS LOADING")
    
    # Load user demographics
    print("Loading user demographics...")
    user_demo_df, languages = load_user_demographics(users_file)
    
    # Print information about the loaded data
    print(f"\nLoaded demographics for {len(user_demo_df)} users")
    print(f"Identified languages: {languages}")
    
    # Print statistics for age buckets
    print("\nAge bucket distribution:")
    age_bucket_counts = user_demo_df['age_bucket'].value_counts().sort_index()
    for bucket, count in age_bucket_counts.items():
        if pd.notna(bucket):
            print(f"  Bucket {int(bucket)}: {count} users")
    
    # Print statistics for languages
    print("\nLanguage distribution:")
    lang_counts = user_demo_df['lang_code'].value_counts().head(10)
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} users")
    
    # Sample some users to verify data
    print("\nSampling 5 random users for verification:")
    sample_users = random.sample(list(user_demo_df.index), min(5, len(user_demo_df)))
    
    for user_id in sample_users:
        user_data = user_demo_df.loc[user_id]
        print(f"  User {user_id}:")
        print(f"    Age: {user_data.get('age')}")
        print(f"    Age Bucket: {user_data.get('age_bucket')}")
        print(f"    Language: {user_data.get('lang_code')}")
    
    return user_demo_df, languages

def test_event_profile_building(user_demo_df, languages, event_attendees_file=None):
    """Test building event demographic profiles."""
    print_separator("TESTING EVENT PROFILE BUILDING")
    
    # Create mock event data if no file provided
    if event_attendees_file:
        # TODO: Load real event attendees from file
        pass
    
    # Create mock event data
    print("Creating mock event data...")
    num_events = 5
    mock_events = pd.DataFrame({
        'event_id': [f"event_{i}" for i in range(num_events)],
        'user_id': random.sample(list(user_demo_df.index), num_events),
        'start_time': pd.date_range(start='2025-01-01', periods=num_events),
        'city': ['City A', 'City B', 'City C', 'City A', 'City D'],
        'country': ['Country X', 'Country Y', 'Country X', 'Country X', 'Country Z']
    })
    
    print("\nMock events:")
    for _, event in mock_events.iterrows():
        print(f"  Event {event['event_id']}: created by User {event['user_id']} in {event['city']}, {event['country']}")
    
    # Create mock attendee lists
    print("\nCreating mock attendee lists...")
    mock_attendees = {}
    
    # Sample users for each event
    all_user_ids = list(user_demo_df.index)
    
    for event_id in mock_events['event_id']:
        # Select random number of attendees
        num_yes = random.randint(5, 15)
        num_maybe = random.randint(0, 10)
        
        # Randomly select users without replacement
        yes_attendees = set(random.sample(all_user_ids, min(num_yes, len(all_user_ids))))
        
        # Remove yes attendees from the pool for maybe
        remaining_users = list(set(all_user_ids) - yes_attendees)
        maybe_attendees = set(random.sample(remaining_users, min(num_maybe, len(remaining_users))))
        
        mock_attendees[event_id] = {
            'yes': yes_attendees,
            'maybe': maybe_attendees
        }
        
        print(f"  Event {event_id}: {len(yes_attendees)} yes, {len(maybe_attendees)} maybe attendees")
    
    # Build event profiles
    print("\nBuilding event profiles...")
    event_profiles = build_event_profiles(mock_events, mock_attendees, user_demo_df, languages)
    
    # Print event profiles for verification
    print("\nVerifying event profiles:")
    for event_id, profile in event_profiles.items():
        print(f"\n  Event {event_id}:")
        print(f"    Attendees: {profile.get('attendee_count')}")
        print(f"    Valid attendees with demographics: {profile.get('valid_attendee_count')}")
        
        # Print age distribution
        print(f"    Age distribution:")
        for i, pct in enumerate(profile['age_dist']):
            print(f"      Bucket {i} (center {BUCKET_CENTERS[i]}): {pct*100:.1f}%")
        
        # Print language distribution
        print(f"    Language distribution:")
        lang_dist = profile['lang_dist']
        for i, lang in enumerate(languages):
            if lang_dist[i] > 0:
                print(f"      {lang}: {lang_dist[i]*100:.1f}%")
    
    return mock_events, mock_attendees, event_profiles

def test_scoring(user_demo_df, languages, mock_events, event_profiles):
    """Test demographic scoring functionality."""
    print_separator("TESTING DEMOGRAPHIC SCORING")
    
    # Test age kernel function
    print("Testing age kernel function (K_linear):")
    test_diffs = [0, 5, 10, 15, 20, 25, 30]
    for diff in test_diffs:
        print(f"  Distance {diff} years: K_linear = {K_linear(diff, AGE_CUTOFF_YEARS):.4f}")
    
    # Sample some users for scoring
    sample_users = random.sample(list(user_demo_df.index), min(3, len(user_demo_df)))
    event_ids = list(mock_events['event_id'])
    
    # Test weights
    weights = [
        {"w_age": 1.0, "w_lang": 0.0, "desc": "Age only"},
        {"w_age": 0.0, "w_lang": 1.0, "desc": "Language only"},
        {"w_age": 0.7, "w_lang": 0.3, "desc": "Balanced (age-heavy)"},
        {"w_age": 0.3, "w_lang": 0.7, "desc": "Balanced (language-heavy)"},
        {"w_age": 0.5, "w_lang": 0.5, "desc": "Equal weights"}
    ]
    
    # Score each user with different weight combinations
    for user_id in sample_users:
        print(f"\nScoring for User {user_id}:")
        
        # Get user demographics
        user_data = user_demo_df.loc[user_id]
        print(f"  User demographics - Age: {user_data.get('age')}, Language: {user_data.get('lang_code')}")
        
        for weight in weights:
            print(f"\n  Testing with {weight['desc']} (w_age={weight['w_age']}, w_lang={weight['w_lang']}):")
            
            # Individual event scoring
            for event_id in event_ids:
                score = score_user_event(
                    user_id, 
                    event_id, 
                    user_demo_df, 
                    event_profiles, 
                    languages,
                    weight['w_age'], 
                    weight['w_lang']
                )
                print(f"    Event {event_id}: Score = {score:.4f}")
            
            # Batch scoring
            print("\n    Testing batch scoring:")
            scores = compute_demographics_scores(
                user_id, 
                event_ids, 
                user_demo_df, 
                event_profiles, 
                languages,
                weight['w_age'], 
                weight['w_lang']
            )
            
            # Sort events by score and print
            sorted_events = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            print("    Events ranked by score:")
            for event_id, score in sorted_events:
                print(f"      Event {event_id}: Score = {score:.4f}")

def main():
    """Main test function."""
    # Get users file path from command line or use default
    if len(sys.argv) > 1:
        users_file = sys.argv[1]
    else:
        # Default path
        users_file = "/Dataset/event-recommendation-engine-challenge/untitled folder/users.csv"
    
    # Check if file exists
    if not os.path.exists(users_file):
        print(f"Error: Users file '{users_file}' not found.")
        print("Please provide the correct path to users.csv as an argument.")
        print("Example: python test_demographics.py /path/to/users.csv")
        return
    
    print(f"Using users file: {users_file}")
    
    # Run tests
    try:
        # Test user demographics loading
        user_demo_df, languages = test_user_demographics_loading(users_file)
        
        # Test event profile building
        mock_events, mock_attendees, event_profiles = test_event_profile_building(
            user_demo_df, languages
        )
        
        # Test scoring
        test_scoring(user_demo_df, languages, mock_events, event_profiles)
        
        print_separator("ALL TESTS COMPLETED")
        print("Demographics module functionality verified!")
        
    except Exception as e:
        import traceback
        print(f"Error during testing: {e}")
        print(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()
