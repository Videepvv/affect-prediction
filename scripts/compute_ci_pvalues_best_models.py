"""
Compute confidence intervals and p-values for the best model of each state.
Uses bootstrap for CI and permutation tests for p-values.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
import json
import warnings
warnings.filterwarnings('ignore')

def build_model_from_params(model_name, params):
    """Build sklearn model from saved parameters."""
    if model_name == 'LogisticRegression':
        return LogisticRegression(**params, random_state=42, max_iter=1000)
    elif model_name == 'RandomForest':
        return RandomForestClassifier(**params, random_state=42)
    elif model_name == 'SVM':
        return SVC(**params, random_state=42, probability=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def build_feature_matrix(df, modality):
    """Extract features based on modality."""
    if modality == 'prosodic':
        # Extract prosodic features (88 features)
        prosodic_cols = [col for col in df.columns if any(
            keyword in col.lower() for keyword in 
            ['f0', 'loudness', 'jitter', 'shimmer', 'hnr', 'mfcc', 
             'spectral', 'formant', 'pcm', 'lsp', 'alpha']
        )]
        return df[prosodic_cols].values
    
    elif modality == 'transcript':
        # Generate sentence embeddings
        model = SentenceTransformer('all-mpnet-base-v2')
        transcripts = df['transcript'].fillna('').tolist()
        embeddings = model.encode(transcripts, show_progress_bar=False)
        return embeddings
    
    elif modality == 'face':
        # Extract OpenFace features
        face_cols = [col for col in df.columns if col.startswith('openface_')]
        face_features = df[face_cols].fillna(0).values
        return face_features
    
    elif modality == 'prosodic+transcript':
        # Combine prosodic and transcript
        prosodic_features = build_feature_matrix(df, 'prosodic')
        transcript_features = build_feature_matrix(df, 'transcript')
        return np.hstack([prosodic_features, transcript_features])
    
    elif modality == 'transcript+face':
        # Combine transcript and face
        transcript_features = build_feature_matrix(df, 'transcript')
        face_features = build_feature_matrix(df, 'face')
        return np.hstack([transcript_features, face_features])
    
    elif modality == 'prosodic+face':
        # Combine prosodic and face
        prosodic_features = build_feature_matrix(df, 'prosodic')
        face_features = build_feature_matrix(df, 'face')
        return np.hstack([prosodic_features, face_features])
    
    elif modality == 'all':
        # Combine all three
        prosodic_features = build_feature_matrix(df, 'prosodic')
        transcript_features = build_feature_matrix(df, 'transcript')
        face_features = build_feature_matrix(df, 'face')
        return np.hstack([prosodic_features, transcript_features, face_features])
    
    else:
        raise ValueError(f"Unknown modality: {modality}")

def run_logo_cv(X, y, groups, model_params, model_name):
    """Run Leave-One-Group-Out CV and return fold-level AUROCs."""
    logo = LeaveOneGroupOut()
    fold_aurocs = []
    
    for train_idx, test_idx in logo.split(X, y, groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Skip if test set doesn't have both classes
        if len(np.unique(y_test)) < 2:
            continue
        
        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train and predict
        model = build_model_from_params(model_name, model_params)
        model.fit(X_train_scaled, y_train)
        y_probs = model.predict_proba(X_test_scaled)[:, 1]
        
        # Compute AUROC for this fold
        try:
            auroc = roc_auc_score(y_test, y_probs)
            fold_aurocs.append(auroc)
        except:
            continue
    
    return np.array(fold_aurocs)

def bootstrap_ci(fold_aurocs, n_bootstrap=1000, ci=95):
    """Compute bootstrap confidence interval for mean AUROC."""
    n_folds = len(fold_aurocs)
    bootstrap_means = []
    
    for _ in range(n_bootstrap):
        # Resample folds with replacement
        resampled = np.random.choice(fold_aurocs, size=n_folds, replace=True)
        bootstrap_means.append(np.mean(resampled))
    
    bootstrap_means = np.array(bootstrap_means)
    
    # Compute percentile-based CI
    alpha = (100 - ci) / 2
    lower = np.percentile(bootstrap_means, alpha)
    upper = np.percentile(bootstrap_means, 100 - alpha)
    
    return lower, upper

def permutation_test(X, y, groups, model_params, model_name, n_permutations=1000):
    """
    Compute p-value using permutation test.
    H0: Model is no better than chance (AUROC = 0.5)
    """
    # Get actual AUROC
    actual_aurocs = run_logo_cv(X, y, groups, model_params, model_name)
    actual_mean = np.mean(actual_aurocs)
    
    # Run permutations
    perm_aurocs = []
    for i in range(n_permutations):
        if i % 100 == 0:
            print(f"    Permutation {i}/{n_permutations}...", end='\r')
        
        # Shuffle labels
        y_perm = np.random.permutation(y)
        
        # Compute AUROC with permuted labels
        try:
            perm_fold_aurocs = run_logo_cv(X, y_perm, groups, model_params, model_name)
            perm_aurocs.append(np.mean(perm_fold_aurocs))
        except:
            continue
    
    perm_aurocs = np.array(perm_aurocs)
    
    # Compute p-value (one-tailed: actual > null)
    p_value = np.mean(perm_aurocs >= actual_mean)
    
    return p_value, actual_mean, perm_aurocs

def process_state_config(state, window, modality, model_name, best_params, data_file):
    """Process one state configuration and compute CI + p-value."""
    print(f"\n{'='*80}")
    print(f"Processing: {state} ({window}, {modality}, {model_name})")
    print(f"{'='*80}")
    
    # Load data
    df = pd.read_csv(data_file)
    
    # Create binary target
    df['target'] = (df['state'] == state).astype(int)
    
    # Build feature matrix
    print(f"Building features for modality: {modality}...")
    X = build_feature_matrix(df, modality)
    y = df['target'].values
    groups = df['groupID'].values
    
    print(f"Feature matrix: {X.shape}, Target: {y.shape}")
    print(f"Positive samples: {y.sum()}, Negative samples: {len(y) - y.sum()}")
    
    # Run LOGO CV to get fold-level AUROCs
    print("Running LOGO CV...")
    fold_aurocs = run_logo_cv(X, y, groups, best_params, model_name)
    
    mean_auroc = np.mean(fold_aurocs)
    std_auroc = np.std(fold_aurocs)
    
    print(f"Fold AUROCs: {fold_aurocs}")
    print(f"Mean AUROC: {mean_auroc:.3f} ± {std_auroc:.3f}")
    
    # Compute bootstrap CI
    print("Computing bootstrap confidence intervals (1000 iterations)...")
    ci_lower, ci_upper = bootstrap_ci(fold_aurocs, n_bootstrap=1000, ci=95)
    
    print(f"95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
    
    # Compute permutation test p-value
    print("Running permutation test (1000 permutations)...")
    p_value, _, perm_dist = permutation_test(X, y, groups, best_params, model_name, n_permutations=1000)
    
    print(f"P-value (vs chance): {p_value:.4f}")
    
    significance = ""
    if p_value < 0.001:
        significance = "***"
    elif p_value < 0.01:
        significance = "**"
    elif p_value < 0.05:
        significance = "*"
    else:
        significance = "ns"
    
    print(f"Significance: {significance}")
    
    return {
        'state': state,
        'window': window,
        'modality': modality,
        'model': model_name,
        'mean_auroc': mean_auroc,
        'std_auroc': std_auroc,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'p_value': p_value,
        'significance': significance,
        'n_folds': len(fold_aurocs),
        'n_positive': int(y.sum()),
        'n_samples': len(y)
    }

def main():
    # File paths for each window size
    data_files = {
        '5s': 'data/merged/reports_agg_5s_windows_transcripts_openface_preprocessed.csv',
        '10s': 'data/merged/reports_agg_10s_windows_transcripts_openface_preprocessed.csv',
        '20s': 'data/merged/reports_agg_20s_windows_transcripts_openface_preprocessed.csv',
        '30s': 'data/merged/reports_agg_30s_windows_transcripts_openface_preprocessed.csv'
    }
    
    # Load all window results
    results_files = {
        '5s': 'data/results_multimodal/multimodal_optuna_5s_results.csv',
        '10s': 'data/results_multimodal/multimodal_optuna_10s_results.csv',
        '20s': 'data/results_multimodal/multimodal_optuna_20s_results.csv',
        '30s': 'data/results_multimodal/multimodal_optuna_30s_results.csv'
    }
    
    all_results = []
    for window, file in results_files.items():
        df = pd.read_csv(file)
        df['window'] = window
        all_results.append(df)
    
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # Find globally best config for each state
    best_configs = []
    for state in combined_results['state'].unique():
        state_results = combined_results[combined_results['state'] == state]
        best_idx = state_results['auroc_mean'].idxmax()
        best_row = state_results.loc[best_idx]
        
        best_configs.append({
            'state': state,
            'window': best_row['window'],
            'modality': best_row['modality'],
            'model': best_row['model'],
            'best_params': json.loads(best_row['best_params']),
            'expected_auroc': best_row['auroc_mean']
        })
        
        print(f"{state}: {best_row['window']} | {best_row['modality']} | {best_row['model']} | AUROC={best_row['auroc_mean']:.3f}")
    
    # Process each state
    all_stats = []
    for config in best_configs:
        data_file = data_files[config['window']]
        
        stats = process_state_config(
            state=config['state'],
            window=config['window'],
            modality=config['modality'],
            model_name=config['model'],
            best_params=config['best_params'],
            data_file=data_file
        )
        
        stats['expected_auroc'] = config['expected_auroc']
        all_stats.append(stats)
    
    # Create summary DataFrame
    stats_df = pd.DataFrame(all_stats)
    
    # Sort by mean AUROC
    stats_df = stats_df.sort_values('mean_auroc', ascending=False)
    
    print("\n" + "="*80)
    print("FINAL SUMMARY - CONFIDENCE INTERVALS AND P-VALUES")
    print("="*80)
    print()
    
    for _, row in stats_df.iterrows():
        print(f"{row['state']} ({row['window']}, {row['modality']}, {row['model']})")
        print(f"  AUROC: {row['mean_auroc']:.3f} [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]")
        print(f"  P-value: {row['p_value']:.4f} {row['significance']}")
        print()
    
    # Save to CSV
    output_file = 'data/results_multimodal/global_best_ci_pvalues.csv'
    stats_df.to_csv(output_file, index=False)
    print(f"Results saved to: {output_file}")
    
    # Also create a nicely formatted table
    print("\n" + "="*80)
    print("FORMATTED TABLE")
    print("="*80)
    print()
    
    display_df = stats_df[[
        'state', 'window', 'modality', 'model', 'mean_auroc', 
        'ci_lower', 'ci_upper', 'p_value', 'significance'
    ]].copy()
    
    # Create CI column
    display_df['95% CI'] = display_df.apply(
        lambda x: f"[{x['ci_lower']:.3f}, {x['ci_upper']:.3f}]", axis=1
    )
    
    display_df = display_df[[
        'state', 'window', 'modality', 'model', 'mean_auroc', '95% CI', 'p_value', 'significance'
    ]]
    
    display_df.columns = ['State', 'Window', 'Modality', 'Model', 'AUROC', '95% CI', 'P-value', 'Sig']
    
    print(display_df.to_string(index=False))

if __name__ == "__main__":
    import sys
    np.random.seed(42)  # For reproducibility
    main()
