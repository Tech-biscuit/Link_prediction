#!/usr/bin/env python3
"""
Evaluation Runner with Fixed NaN Handling

This script runs the recommendation evaluation with fixes for NaN issues in the interest
component, improved error handling, and better correlation analysis.
"""

import os
import sys
import time
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import traceback

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))  # Add parent directory

# Import project modules with proper error handling
try:
    # Import from evaluation module
    from Model.evaluation.data_handler import load_all_data, split_train_data_chronological
    from Model.evaluation.profile_builder import build_all_user_profiles
    from Model.evaluation.candidate_filter import filter_candidate_events
    from Model.evaluation.scoring_engine import (
        batch_compute_predictions,
        sanitize_interest_score  # Import our added sanitization function
    )
    from Model.evaluation.metrics_calculator import (
        compute_evaluation_metrics,
        generate_component_contribution_analysis,
        print_evaluation_summary
    )
    
    # Print successful imports
    print("Successfully imported all evaluation modules")
    
except Exception as e:
    print(f"ERROR: Failed to import required modules: {e}")
    traceback.print_exc()
    sys.exit(1)

def configure_evaluation(base_path: str) -> Dict[str, Any]:
    """
    Configure the evaluation by setting up paths and parameters.
    
    Parameters:
    -----------
    base_path : str
        Base path to data files
    
    Returns:
    --------
    Dict[str, Any]
        Evaluation configuration
    """
    print("\n=== Configuring Evaluation ===")
    
    # Ensure path ends with slash
    if not base_path.endswith("/"):
        base_path += "/"
    
    # Set up data paths
    config = {
        'base_path': base_path,
        'users_file': f"{base_path}users.csv",
        'events_file': f"{base_path}events.csv",
        'train_file': f"{base_path}train.csv",
        'graph_file': f"{base_path}user_graph.gpickle",
        'event_attendees_file': f"{base_path}event_attendees.csv",
    }
    
    # Component weights
    config['component_weights'] = {
        'social': 0.5,       # Increased based on highest correlation
        'interest': 0.2,     # Reduced due to data issues
        'temporal': 0.2,     # Good correlation but less reliable
        'demographic': 0.1   # Lowest weight due to limited data
    }
    
    # Social link prediction parameters
    # Former Katz parameters, kept for backward compatibility
    config['katz_params'] = {
        'beta': 0.05,
        'max_depth': 3,
        'threshold': 1e-5,
        'local': True
    }

    # New Adamic-Adar parameters
    config['adamic_adar_params'] = {
        'min_degree': 2,
        'verbose': False
    }

    # Set which algorithm to use for social scoring
    config['social_algorithm'] = 'adamic_adar'  # Options: 'katz', 'adamic_adar'
    
    # Interest parameters
    config['interest_params'] = {
        'decay_half_life_days': 30.0,
        'weighting': 'tfidf',
        'similarity': 'cosine',
        'now': datetime.utcnow(),
        'verbose': False
    }
    
    # Temporal parameters
    config['temporal_params'] = {
        'LAPLACE_LAMBDA': 1.0,
        'TIME_BIN_THRESHOLDS': {
            'coarse': 100,
            'medium': 500
        },
        'verbose': False
    }
    
    # Demographic parameters
    config['demographic_params'] = {
        'current_year': 2023,
        'top_n_languages': 10,
        'w_age': 0.7,
        'w_lang': 0.3
    }
    
    # Metrics parameters
    config['metrics_params'] = {
        'K_values': [5, 10, 20],
        'classification_threshold': 0.5
    }
    
    # Filter parameters
    config['filter_params'] = {
        'geo_filter': True,
        'city_match_only': False,
        'max_candidates_per_user': 100
    }
    
    # Test/train split parameters
    config['split_params'] = {
        'test_ratio': 0.2,
        'min_interactions_per_user_for_test': 2
    }
    
    print(f"Configuration set up with data at: {base_path}")
    print(f"Component weights: {config['component_weights']}")
    print(f"Social algorithm: {config['social_algorithm']}")
    
    return config

def run_evaluation(config: Dict[str, Any], verbose: bool = False) -> Dict[str, Any]:
    """
    Run the full evaluation pipeline with error handling.
    
    Parameters:
    -----------
    config : Dict[str, Any]
        Evaluation configuration
    verbose : bool
        Whether to print verbose information
    
    Returns:
    --------
    Dict[str, Any]
        Evaluation results
    """
    start_time = time.time()
    results = {'success': False, 'errors': []}
    
    print("\n=== Starting Evaluation Pipeline ===")
    
    # Step 1: Load data
    try:
        print("\nLoading data...")
        data = load_all_data(config)
        print(f"Loaded {len(data['original_train_df'])} training records")
        print(f"Loaded {len(data['events_df'])} events")
        print(f"Loaded {len(data['users_df'])} users")
        
        results['data_stats'] = {
            'train_records': len(data['original_train_df']),
            'events': len(data['events_df']),
            'users': len(data['users_df'])
        }
    except Exception as e:
        error_msg = f"ERROR: Failed to load data: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        results['errors'].append(error_msg)
        return results
    
    # Step 2: Split data
    try:
        print("\nSplitting data...")
        local_train_df, local_test_df = split_train_data_chronological(
            data['original_train_df'],
            test_ratio=config['split_params']['test_ratio'],
            min_interactions_per_user_for_test=config['split_params']['min_interactions_per_user_for_test']
        )
        
        print(f"Training set: {len(local_train_df)} records")
        print(f"Test set: {len(local_test_df)} records")
        
        # Check if interested or actual_interested column exists
        if 'interested' in local_test_df.columns:
            print(f"Test set has {local_test_df['interested'].sum()} positive examples")
        else:
            print(f"Test set positive examples: {int(local_test_df.get('actual_interested', 0).sum())}")
        
        # Determine positive examples count
        if 'interested' in local_test_df.columns:
            test_positives = int(local_test_df['interested'].sum())
        else:
            test_positives = int(local_test_df.get('actual_interested', 0).sum())
            
        results['split_stats'] = {
            'train_size': len(local_train_df),
            'test_size': len(local_test_df),
            'test_positives': test_positives
        }
    except Exception as e:
        error_msg = f"ERROR: Failed to split data: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        results['errors'].append(error_msg)
        return results
    
    # Step 3: Build user profiles
    try:
        print("\nBuilding user profiles...")
        # Update interest params with verbose setting
        interest_params = config['interest_params'].copy()
        interest_params['verbose'] = verbose
        
        # Update temporal params with verbose setting
        temporal_params = config['temporal_params'].copy()
        temporal_params['verbose'] = verbose
        
        # Build profiles
        user_interest_profiles, user_temporal_patterns = build_all_user_profiles(
            local_train_df, data['events_df'], interest_params, temporal_params
        )
        
        print(f"Built {len(user_interest_profiles)} user interest profiles")
        print(f"Built {len(user_temporal_patterns)} user temporal patterns")
        
        # Log any potential issues with interest profiles
        if len(user_interest_profiles) < local_train_df['user'].nunique():
            missing_profiles = local_train_df['user'].nunique() - len(user_interest_profiles)
            print(f"WARNING: {missing_profiles} users with training data do not have interest profiles")
            results['warnings'] = results.get('warnings', []) + [
                f"{missing_profiles} users with training data do not have interest profiles"
            ]
        
        results['profile_stats'] = {
            'interest_profiles': len(user_interest_profiles),
            'temporal_patterns': len(user_temporal_patterns)
        }
    except Exception as e:
        error_msg = f"ERROR: Failed to build user profiles: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        results['errors'].append(error_msg)
        return results
    
    # Step 4: Generate test predictions
    try:
        print("\nGenerating predictions...")
        
        # Extract test user-event pairs
        test_pairs = list(zip(local_test_df['user'], local_test_df['event']))
        print(f"Generating predictions for {len(test_pairs)} user-event pairs")
        
        # Compute predictions
        predictions = batch_compute_predictions(
            test_pairs,
            data['users_df'],
            data['events_df'],
            data['user_graph'],
            data['event_attendees_df'],
            data['user_join_times'],
            user_interest_profiles,
            user_temporal_patterns,
            component_weights=config['component_weights'],
            katz_params_config=config['katz_params'],
            adamic_adar_params_config=config['adamic_adar_params'],
            social_algorithm=config['social_algorithm'],
            interest_params_config=config['interest_params'],
            temporal_params_config=config['temporal_params'],
            demographic_params_config=config['demographic_params'],
            geo_filter=config['filter_params']['geo_filter'],
            city_match_only=config['filter_params']['city_match_only'],
            verbose=verbose
        )
        
        print(f"Generated {len(predictions)} predictions")
        
        # Convert predictions to DataFrame for evaluation
        # Create a results dataframe with predictions - handle potential column differences
        results_list = []
        for pair, pred in predictions.items():
            user_id, event_id = pair
            
            # Find the matching test entry
            test_entry = local_test_df[(local_test_df['user'] == user_id) & 
                                       (local_test_df['event'] == event_id)]
            
            if test_entry.empty:
                print(f"WARNING: No test entry found for user {user_id}, event {event_id}")
                continue
                
            # Determine actual interest value - could be in 'interested' or 'actual_interested' column
            if 'interested' in test_entry.columns:
                actual_interest = int(test_entry['interested'].iloc[0])
            else:
                # If there's no interest column, assume it's not interested
                actual_interest = 0
                
            # Create result dictionary
            result = {
                'user_id': user_id,
                'event_id': event_id,
                'actual_interested': actual_interest,
                'predicted_score': pred['combined_score'],
                'social_score': pred['social_score'],
                'interest_score': pred['interest_score'],
                'temporal_score': pred['temporal_score'],
                'demographic_score': pred['demographic_score'],
                'in_candidate_set': pred['in_candidate_set']
            }
            
            results_list.append(result)
            
        # Create the DataFrame
        results_df = pd.DataFrame(results_list)
        
        # Check for missing or invalid predictions
        nan_combined = results_df['predicted_score'].isna().sum()
        nan_social = results_df['social_score'].isna().sum()
        nan_interest = results_df['interest_score'].isna().sum()
        nan_temporal = results_df['temporal_score'].isna().sum()
        nan_demographic = results_df['demographic_score'].isna().sum()
        
        # Log NaN statistics
        if nan_combined + nan_social + nan_interest + nan_temporal + nan_demographic > 0:
            nan_msg = f"WARNING: Found NaN scores - combined: {nan_combined}, social: {nan_social}, " \
                      f"interest: {nan_interest}, temporal: {nan_temporal}, demographic: {nan_demographic}"
            print(nan_msg)
            results['warnings'] = results.get('warnings', []) + [nan_msg]
            
            # Fix NaN values in scores - use our sanitize function
            for col in ['predicted_score', 'social_score', 'interest_score', 'temporal_score', 'demographic_score']:
                results_df[col] = results_df[col].apply(lambda x: sanitize_interest_score(x))
        
        # Filter to candidate events only for main evaluation
        candidate_df = results_df[results_df['in_candidate_set']]
        print(f"Filtered to {len(candidate_df)} events in candidate sets")
        
        # Calculate ratio of candidates to total
        candidate_ratio = len(candidate_df) / len(results_df) if len(results_df) > 0 else 0
        print(f"Candidate ratio: {candidate_ratio:.2%}")
        
        results['prediction_stats'] = {
            'total_predictions': len(results_df),
            'candidate_predictions': len(candidate_df),
            'candidate_ratio': candidate_ratio
        }
    except Exception as e:
        error_msg = f"ERROR: Failed to generate predictions: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        results['errors'].append(error_msg)
        return results
    
    # Step 5: Evaluate results
    try:
        print("\nEvaluating results...")
        
        # Compute metrics
        metrics = compute_evaluation_metrics(candidate_df, config['metrics_params'])
        
        # Print evaluation summary
        print_evaluation_summary(metrics)
        
        # Analyze component contributions
        component_analysis = generate_component_contribution_analysis(
            candidate_df, config['component_weights']
        )
        
        # Print component analysis
        print("\n===== Component Contribution Analysis =====")
        print("Correlations with actual interest:")
        for component, corr in component_analysis['correlation_ranking'].items():
            print(f"  {component}: {corr:.4f}")
        
        print("\nComponent weights used:")
        for component, weight in config['component_weights'].items():
            print(f"  {component}: {weight:.2f}")
        
        # Save results
        results['metrics'] = metrics
        results['component_analysis'] = component_analysis
        results['success'] = True
        
        # Calculate elapsed time
        elapsed_time = time.time() - start_time
        print(f"\nEvaluation completed in {elapsed_time:.2f} seconds")
        results['elapsed_time'] = elapsed_time
        
    except Exception as e:
        error_msg = f"ERROR: Failed to evaluate results: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        results['errors'].append(error_msg)
        return results
    
    # Save full results dataframe for further analysis
    results['results_df'] = results_df
    
    return results

def print_recommendation_examples(results: Dict[str, Any], top_n: int = 5) -> None:
    """
    Print examples of successful and unsuccessful recommendations.
    
    Parameters:
    -----------
    results : Dict[str, Any]
        Evaluation results
    top_n : int
        Number of examples to print
    """
    if 'results_df' not in results:
        print("No results dataframe available to display examples")
        return
    
    df = results['results_df']
    
    print("\n===== Recommendation Examples =====")
    
    # Successful recommendations (high score, user was interested)
    successful = df[df['actual_interested'] == 1].sort_values('predicted_score', ascending=False).head(top_n)
    print(f"\nTop {len(successful)} successful recommendations:")
    for i, (_, row) in enumerate(successful.iterrows(), 1):
        print(f"{i}. User {row['user_id']} - Event {row['event_id']}")
        print(f"   Score: {row['predicted_score']:.4f} (social: {row['social_score']:.2f}, " 
              f"interest: {row['interest_score']:.2f}, temporal: {row['temporal_score']:.2f}, "
              f"demographic: {row['demographic_score']:.2f})")
    
    # Unsuccessful recommendations (high score, user was not interested)
    unsuccessful = df[(df['actual_interested'] == 0) & (df['predicted_score'] > 0.5)].sort_values(
        'predicted_score', ascending=False).head(top_n)
    print(f"\nTop {len(unsuccessful)} unsuccessful recommendations (false positives):")
    for i, (_, row) in enumerate(unsuccessful.iterrows(), 1):
        print(f"{i}. User {row['user_id']} - Event {row['event_id']}")
        print(f"   Score: {row['predicted_score']:.4f} (social: {row['social_score']:.2f}, " 
              f"interest: {row['interest_score']:.2f}, temporal: {row['temporal_score']:.2f}, "
              f"demographic: {row['demographic_score']:.2f})")
    
    # Missed recommendations (low score, user was interested)
    missed = df[(df['actual_interested'] == 1) & (df['predicted_score'] < 0.2)].sort_values(
        'predicted_score').head(top_n)
    print(f"\nTop {len(missed)} missed recommendations (false negatives):")
    for i, (_, row) in enumerate(missed.iterrows(), 1):
        print(f"{i}. User {row['user_id']} - Event {row['event_id']}")
        print(f"   Score: {row['predicted_score']:.4f} (social: {row['social_score']:.2f}, " 
              f"interest: {row['interest_score']:.2f}, temporal: {row['temporal_score']:.2f}, "
              f"demographic: {row['demographic_score']:.2f})")

def save_component_correlations(results: Dict[str, Any], output_file: str) -> None:
    """
    Save component correlation analysis to a CSV file.
    
    Parameters:
    -----------
    results : Dict[str, Any]
        Evaluation results
    output_file : str
        Path to output file
    """
    if 'component_analysis' not in results:
        print("No component analysis available to save")
        return
    
    analysis = results['component_analysis']
    
    # Extract correlations
    correlations = {}
    for component, corr in analysis['correlation_ranking'].items():
        # Remove _score suffix for cleaner names
        component_name = component.replace('_score', '')
        correlations[component_name] = corr
    
    # Extract weights
    weights = {}
    for component, weight in analysis['component_weights'].items():
        weights[component] = weight
    
    # Calculate weight/correlation ratios
    weight_corr_ratios = {}
    for component in weights:
        corr_key = f"{component}_score"
        if corr_key in analysis['correlation_ranking']:
            corr = analysis['correlation_ranking'][corr_key]
            if corr != 0 and not np.isnan(corr):
                weight_corr_ratios[component] = weights[component] / abs(corr)
            else:
                weight_corr_ratios[component] = float('nan')
    
    # Create DataFrame
    df = pd.DataFrame({
        'component': list(correlations.keys()),
        'correlation': list(correlations.values()),
        'weight': [weights.get(c.replace('_score', ''), np.nan) for c in analysis['correlation_ranking'].keys()],
        'weight_correlation_ratio': [
            weight_corr_ratios.get(c.replace('_score', ''), np.nan) for c in analysis['correlation_ranking'].keys()
        ]
    })
    
    # Sort by absolute correlation
    df['abs_correlation'] = df['correlation'].abs()
    df = df.sort_values('abs_correlation', ascending=False).drop('abs_correlation', axis=1)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Component correlation analysis saved to {output_file}")

def main():
    """Main entry point for the evaluation runner."""
    # Default data path
    default_path = "/Users/Tim/PycharmProjects/automatic-octo-broccoli/Dataset/event-recommendation-engine-challenge/"
    
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(description="Run event recommendation evaluation")
    parser.add_argument("--data_path", type=str, default=default_path,
                        help=f"Path to data directory (default: {default_path})")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--output", type=str, default="component_correlations.csv",
                        help="Output file for component correlations")
    
    args = parser.parse_args()
    
    # Configure and run evaluation
    config = configure_evaluation(args.data_path)
    results = run_evaluation(config, args.verbose)
    
    # Print recommendation examples if available
    if results.get('success', False):
        print_recommendation_examples(results)
        
        # Save component correlations
        save_component_correlations(results, args.output)

if __name__ == "__main__":
    main()