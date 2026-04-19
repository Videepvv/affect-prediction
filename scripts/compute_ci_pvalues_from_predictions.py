"""
Compute confidence intervals and p-values from saved predictions.
Uses bootstrap for CI and permutation tests for p-values.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def compute_fold_aurocs(df):
    """Compute AUROC for each fold from saved predictions."""
    fold_aurocs = []
    
    for fold in df['fold'].unique():
        fold_df = df[df['fold'] == fold]
        y_true = fold_df['true_label'].values
        y_prob = fold_df['predicted_prob'].values
        
        # Skip if only one class in fold
        if len(np.unique(y_true)) < 2:
            continue
        
        try:
            auroc = roc_auc_score(y_true, y_prob)
            fold_aurocs.append(auroc)
        except:
            continue
    
    return np.array(fold_aurocs)

def bootstrap_ci(fold_aurocs, n_bootstrap=1000, ci=95):
    """Compute bootstrap confidence interval for mean AUROC."""
    n_folds = len(fold_aurocs)
    bootstrap_means = []
    
    np.random.seed(42)  # For reproducibility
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

def permutation_test(df, n_permutations=1000):
    """
    Compute p-value using permutation test on predictions.
    H0: Model is no better than chance (AUROC = 0.5)
    """
    # Get actual fold-level AUROCs
    actual_aurocs = compute_fold_aurocs(df)
    actual_mean = np.mean(actual_aurocs)
    
    # Run permutations by shuffling labels within each fold
    perm_means = []
    
    np.random.seed(42)  # For reproducibility
    for i in range(n_permutations):
        if i % 100 == 0:
            print(f"    Permutation {i}/{n_permutations}...", end='\r')
        
        perm_fold_aurocs = []
        
        for fold in df['fold'].unique():
            fold_df = df[df['fold'] == fold].copy()
            
            # Shuffle labels for this fold
            fold_df['true_label'] = np.random.permutation(fold_df['true_label'].values)
            
            y_true = fold_df['true_label'].values
            y_prob = fold_df['predicted_prob'].values
            
            # Skip if only one class
            if len(np.unique(y_true)) < 2:
                continue
            
            try:
                auroc = roc_auc_score(y_true, y_prob)
                perm_fold_aurocs.append(auroc)
            except:
                continue
        
        if len(perm_fold_aurocs) > 0:
            perm_means.append(np.mean(perm_fold_aurocs))
    
    perm_means = np.array(perm_means)
    
    # Compute p-value (one-tailed: actual > null)
    p_value = np.mean(perm_means >= actual_mean)
    
    print()  # Clear the permutation counter line
    
    return p_value, actual_mean, perm_means

def process_predictions_file_from_df(df):
    """Process predictions dataframe for one state and compute statistics."""
    # Get metadata from first row
    state = df['state'].iloc[0]
    window = df['window'].iloc[0]
    modality = df['modality'].iloc[0]
    model = df['model'].iloc[0]
    expected_auroc = df['expected_auroc'].iloc[0]
    
    print(f"\n{'='*80}")
    print(f"Processing: {state}")
    print(f"{'='*80}")
    
    print(f"State: {state}")
    print(f"Config: {window}, {modality}, {model}")
    print(f"Expected AUROC: {expected_auroc:.3f}")
    print(f"Total predictions: {len(df)}")
    print(f"Number of folds: {df['fold'].nunique()}")
    
    # Compute fold-level AUROCs
    fold_aurocs = compute_fold_aurocs(df)
    mean_auroc = np.mean(fold_aurocs)
    std_auroc = np.std(fold_aurocs)
    
    print(f"\nFold AUROCs: {fold_aurocs}")
    print(f"Mean AUROC: {mean_auroc:.3f} ± {std_auroc:.3f}")
    
    # Compute bootstrap CI
    print("\nComputing bootstrap confidence intervals (1000 iterations)...")
    ci_lower, ci_upper = bootstrap_ci(fold_aurocs, n_bootstrap=1000, ci=95)
    print(f"95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]")
    
    # Compute permutation test p-value
    print("\nRunning permutation test (1000 permutations)...")
    p_value, _, perm_dist = permutation_test(df, n_permutations=1000)
    print(f"P-value (vs chance): {p_value:.4f}")
    
    # Determine significance level
    if p_value < 0.001:
        significance = "***"
    elif p_value < 0.01:
        significance = "**"
    elif p_value < 0.05:
        significance = "*"
    else:
        significance = "ns"
    
    print(f"Significance: {significance}")
    
    # Get sample counts
    n_positive = int(df['true_label'].sum())
    n_samples = len(df)
    
    return {
        'state': state,
        'window': window,
        'modality': modality,
        'model': model,
        'mean_auroc': mean_auroc,
        'std_auroc': std_auroc,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'ci_width': ci_upper - ci_lower,
        'p_value': p_value,
        'significance': significance,
        'n_folds': len(fold_aurocs),
        'n_positive': n_positive,
        'n_samples': n_samples,
        'expected_auroc': expected_auroc
    }

def main():
    # Load combined predictions file
    predictions_file = Path('data/predictions_global_best/all_global_best_predictions.csv')
    
    if not predictions_file.exists():
        print(f"Error: {predictions_file} not found!")
        return
    
    print(f"Loading predictions from: {predictions_file}")
    all_df = pd.read_csv(predictions_file)
    
    # Get unique states
    states = sorted(all_df['state'].unique())
    print(f"\nFound {len(states)} states: {', '.join(states)}")
    
    # Process each state
    all_stats = []
    for state in states:
        state_df = all_df[all_df['state'] == state]
        stats = process_predictions_file_from_df(state_df)
        all_stats.append(stats)
    
    # Create summary DataFrame
    stats_df = pd.DataFrame(all_stats)
    
    # Sort by mean AUROC descending
    stats_df = stats_df.sort_values('mean_auroc', ascending=False)
    
    print("\n" + "="*80)
    print("FINAL SUMMARY - CONFIDENCE INTERVALS AND P-VALUES")
    print("="*80)
    print()
    
    for _, row in stats_df.iterrows():
        ci_str = f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"
        print(f"{row['state']} ({row['window']}, {row['modality']}, {row['model']})")
        print(f"  AUROC: {row['mean_auroc']:.3f} ± {row['std_auroc']:.3f}")
        print(f"  95% CI: {ci_str} (width: {row['ci_width']:.3f})")
        print(f"  P-value: {row['p_value']:.4f} {row['significance']}")
        print(f"  Samples: {row['n_samples']} ({row['n_positive']} positive), Folds: {row['n_folds']}")
        print()
    
    # Save to CSV
    predictions_dir = Path('data/predictions_global_best')
    output_file = predictions_dir / 'ci_pvalues_summary.csv'
    stats_df.to_csv(output_file, index=False)
    print(f"Results saved to: {output_file}")
    
    # Create formatted table
    print("\n" + "="*80)
    print("FORMATTED TABLE")
    print("="*80)
    print()
    
    display_df = stats_df.copy()
    display_df['95% CI'] = display_df.apply(
        lambda x: f"[{x['ci_lower']:.3f}, {x['ci_upper']:.3f}]", axis=1
    )
    display_df['AUROC ± SD'] = display_df.apply(
        lambda x: f"{x['mean_auroc']:.3f} ± {x['std_auroc']:.3f}", axis=1
    )
    
    display_cols = [
        'state', 'window', 'modality', 'model', 
        'AUROC ± SD', '95% CI', 'p_value', 'significance'
    ]
    
    display_df = display_df[display_cols]
    display_df.columns = ['State', 'Window', 'Modality', 'Model', 'AUROC ± SD', '95% CI', 'P-value', 'Sig']
    
    print(display_df.to_string(index=False))
    
    # Additional insights
    print("\n" + "="*80)
    print("STATISTICAL INSIGHTS")
    print("="*80)
    print(f"States with p < 0.001: {len(stats_df[stats_df['p_value'] < 0.001])}/7")
    print(f"States with p < 0.05:  {len(stats_df[stats_df['p_value'] < 0.05])}/7")
    print(f"Mean CI width: {stats_df['ci_width'].mean():.3f}")
    print(f"Narrowest CI: {stats_df.loc[stats_df['ci_width'].idxmin(), 'state']} (width: {stats_df['ci_width'].min():.3f})")
    print(f"Widest CI: {stats_df.loc[stats_df['ci_width'].idxmax(), 'state']} (width: {stats_df['ci_width'].max():.3f})")

if __name__ == "__main__":
    main()
