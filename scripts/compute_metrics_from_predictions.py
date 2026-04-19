"""
Compute AUROC, F1, and Accuracy from saved predictions in predictions_global_best folder.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
from pathlib import Path

def compute_metrics_for_state(df):
    """Compute metrics for a single state's predictions."""
    y_true = df['true_label'].values
    y_pred = df['predicted_label'].values
    y_prob = df['predicted_prob'].values
    
    # Compute metrics
    auroc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    # Count samples
    n_samples = len(y_true)
    n_positive = int(y_true.sum())
    n_negative = n_samples - n_positive
    
    # Confusion matrix counts
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    
    return {
        'auroc': auroc,
        'f1': f1,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'n_samples': n_samples,
        'n_positive': n_positive,
        'n_negative': n_negative,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }

def main():
    # Load all predictions
    predictions_file = Path('/home/videep/research/affect-prediction/data/predictions_global_best/all_global_best_predictions.csv')
    
    if not predictions_file.exists():
        print(f"Error: {predictions_file} not found!")
        return
    
    df = pd.read_csv(predictions_file)
    
    print("=" * 80)
    print("METRICS FROM SAVED PREDICTIONS")
    print("=" * 80)
    print()
    
    # Get unique states
    states = df['state'].unique()
    
    all_metrics = []
    
    for state in sorted(states):
        state_df = df[df['state'] == state]
        metrics = compute_metrics_for_state(state_df)
        
        # Get window and modality info from first row
        window = state_df['window'].iloc[0]
        modality = state_df['modality'].iloc[0]
        model = state_df['model'].iloc[0]
        
        print(f"{state} ({window}, {modality}, {model})")
        print(f"  Samples: {metrics['n_samples']} (Pos: {metrics['n_positive']}, Neg: {metrics['n_negative']})")
        print(f"  AUROC:     {metrics['auroc']:.3f}")
        print(f"  F1 Score:  {metrics['f1']:.3f}")
        print(f"  Accuracy:  {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  Confusion: TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")
        print()
        
        all_metrics.append({
            'state': state,
            'window': window,
            'modality': modality,
            'model': model,
            **metrics
        })
    
    # Create summary DataFrame
    metrics_df = pd.DataFrame(all_metrics)
    
    # Sort by AUROC descending
    metrics_df = metrics_df.sort_values('auroc', ascending=False)
    
    print("=" * 80)
    print("SUMMARY TABLE (sorted by AUROC)")
    print("=" * 80)
    print()
    print(metrics_df[['state', 'auroc', 'f1', 'accuracy', 'precision', 'recall']].to_string(index=False))
    print()
    
    # Overall statistics
    print("=" * 80)
    print("OVERALL STATISTICS")
    print("=" * 80)
    print(f"Mean AUROC:    {metrics_df['auroc'].mean():.3f}")
    print(f"Mean F1:       {metrics_df['f1'].mean():.3f}")
    print(f"Mean Accuracy: {metrics_df['accuracy'].mean():.3f}")
    print(f"Total Samples: {metrics_df['n_samples'].sum()}")
    print()
    
    # Save to CSV
    output_file = 'data/predictions_global_best/computed_metrics.csv'
    metrics_df.to_csv(output_file, index=False)
    print(f"Metrics saved to: {output_file}")

if __name__ == "__main__":
    main()
