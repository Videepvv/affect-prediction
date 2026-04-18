"""
Re-run the best model for each state and save detailed predictions.

This script:
1. Reads the Optuna results to find the best model per state
2. Re-trains that model using LOGO CV
3. Saves predictions with full metadata for error analysis

Usage:
    python save_best_predictions.py --window 5s
    python save_best_predictions.py --window all
"""

import pandas as pd
import numpy as np
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sentence_transformers import SentenceTransformer

import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# Feature extraction (same as optuna script)
# ─────────────────────────────────────────────────────────────

PROSODIC_KEYWORDS = [
    'F0', 'loudness', 'spectral', 'mfcc', 'jitter', 'shimmer',
    'HNR', 'logRel', 'frequency', 'bandwidth', 'amplitude',
    'alpha', 'hammarberg', 'slope', 'Voiced', 'Unvoiced',
    'equivalentSoundLevel', 'Peaks'
]


def get_prosodic_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns
            if any(kw in col for kw in PROSODIC_KEYWORDS)
            and not col.startswith('openface')]


def get_openface_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns if col.startswith('openface')]


def get_prosodic_features(df: pd.DataFrame) -> np.ndarray:
    cols = get_prosodic_columns(df)
    features = df[cols].values.astype(np.float64)
    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0
        else:
            features[mask, i] = col_means[i]
    return features


def get_face_features(df: pd.DataFrame) -> np.ndarray:
    cols = get_openface_columns(df)
    features = df[cols].values.astype(np.float64)
    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0
        else:
            features[mask, i] = col_means[i]
    return features


def get_sentence_embeddings(texts: List[str],
                            model_name: str = 'all-mpnet-base-v2') -> np.ndarray:
    model = SentenceTransformer(model_name)
    clean_texts = [str(t) if pd.notna(t) else "" for t in texts]
    embeddings = model.encode(
        clean_texts,
        batch_size=64,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings


def build_feature_matrix(df: pd.DataFrame, modality: str,
                        embedding_model: str = 'all-mpnet-base-v2') -> np.ndarray:
    """Build feature matrix based on modality specification."""
    features = []
    
    if 'prosodic' in modality:
        features.append(get_prosodic_features(df))
    
    if 'transcript' in modality:
        features.append(get_sentence_embeddings(df['transcript'].tolist(), embedding_model))
    
    if 'face' in modality:
        features.append(get_face_features(df))
    
    return np.concatenate(features, axis=1)


# ─────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────

def build_binary_dataset(df: pd.DataFrame,
                         target_state: str,
                         seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced binary dataset for one state."""
    rng = np.random.default_rng(seed)
    
    pos_mask = df['labels'] == target_state
    neg_pool_mask = ~pos_mask
    
    pos_idx = df.index[pos_mask].values
    neg_pool_idx = df.index[neg_pool_mask].values
    
    n_pos = len(pos_idx)
    neg_idx = rng.choice(neg_pool_idx, size=min(n_pos, len(neg_pool_idx)),
                         replace=False)
    
    indices = np.concatenate([pos_idx, neg_idx])
    labels = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))])
    groups = df.loc[indices, 'groupID'].values
    
    return indices, labels, groups


# ─────────────────────────────────────────────────────────────
# Model building from hyperparameters
# ─────────────────────────────────────────────────────────────

def build_model_from_params(model_name: str, params: Dict) -> object:
    """Build scikit-learn model from saved hyperparameters."""
    if model_name == 'LogisticRegression':
        C = params.get('lr_C', 1.0)
        penalty = params.get('lr_penalty', 'l2')
        solver = 'saga' if penalty == 'l1' else 'lbfgs'
        return LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=2000,
            random_state=42,
            class_weight='balanced',
        )
    
    elif model_name == 'RandomForest':
        return RandomForestClassifier(
            n_estimators=params.get('rf_n_estimators', 100),
            max_depth=params.get('rf_max_depth', None),
            min_samples_split=params.get('rf_min_samples_split', 2),
            min_samples_leaf=params.get('rf_min_samples_leaf', 1),
            max_features=params.get('rf_max_features', 'sqrt'),
            random_state=42,
            class_weight='balanced',
        )
    
    elif model_name == 'SVM':
        return SVC(
            C=params.get('svm_C', 1.0),
            kernel=params.get('svm_kernel', 'rbf'),
            gamma=params.get('svm_gamma', 'scale'),
            class_weight='balanced',
            probability=True,
            random_state=42,
        )
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─────────────────────────────────────────────────────────────
# Prediction with LOGO CV
# ─────────────────────────────────────────────────────────────

def run_logo_with_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    indices: np.ndarray,  # Original df indices
    df: pd.DataFrame,     # Full dataframe for metadata
    target_state: str,
    model,
) -> pd.DataFrame:
    """
    Run LOGO CV and collect all predictions with metadata.
    
    Returns DataFrame with columns:
        - sample_idx: original dataframe index
        - participantID, groupID, transcript, startTime, endTime
        - true_label: 0 or 1
        - pred_label: 0 or 1
        - pred_proba: probability of positive class
        - fold_group: which group was held out for this prediction
        - correct: boolean
    """
    logo = LeaveOneGroupOut()
    predictions = []
    
    for train_idx, test_idx in logo.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        g_te = groups[test_idx]
        
        # Skip if train has only one class
        if len(np.unique(y_tr)) < 2:
            continue
        
        # Scale
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
        
        # Train
        model.fit(X_tr, y_tr)
        
        # Predict
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = model.predict(X_te)
        
        # Get original indices for test samples
        test_original_idx = indices[test_idx]
        
        # Collect metadata
        for i, orig_idx in enumerate(test_original_idx):
            row = df.loc[orig_idx]
            predictions.append({
                'sample_idx': orig_idx,
                'state': target_state,
                'participantID': row.get('participantID', row.get('participant', '')),
                'groupID': row['groupID'],
                'transcript': row['transcript'],
                'startTime': row.get('startTime', ''),
                'endTime': row.get('endTime', ''),
                'videoTime': row.get('videoTime', ''),
                'true_label': int(y_te[i]),
                'pred_label': int(y_pred[i]),
                'pred_proba': float(y_prob[i]),
                'fold_group': int(g_te[i]),
                'correct': int(y_pred[i]) == int(y_te[i]),
            })
    
    return pd.DataFrame(predictions)


# ─────────────────────────────────────────────────────────────
# Main execution
# ─────────────────────────────────────────────────────────────

def process_state_window(
    state: str,
    window: str,
    best_config: Dict,
    data_dir: Path,
    output_dir: Path,
):
    """Process one state for one window size."""
    
    print(f"\n{'='*70}")
    print(f"Processing: {state} @ {window}")
    print(f"  Modality: {best_config['modality']}")
    print(f"  Model: {best_config['model']}")
    print(f"  AUROC: {best_config['auroc_mean']:.3f}")
    print(f"{'='*70}")
    
    # Load data
    data_file = data_dir / f"reports_agg_{window}_windows_transcripts_openface_preprocessed.csv"
    if not data_file.exists():
        print(f"  WARNING: Data file not found: {data_file}")
        return None
    
    print(f"  Loading: {data_file.name}")
    df = pd.read_csv(data_file, low_memory=False)
    
    # Create single labels column from label1/2/3
    # For binary classification, just check if state appears in any label column
    df['labels'] = df.apply(
        lambda row: state if state in [row.get('label1'), row.get('label2'), row.get('label3')] 
        else 'other',
        axis=1
    )
    
    # Build dataset
    indices, labels, groups = build_binary_dataset(df, state, seed=42)
    
    print(f"  Dataset: {len(labels)} samples ({labels.sum():.0f} positive)")
    print(f"  Groups: {len(np.unique(groups))}")
    
    # Build features
    print(f"  Building features...")
    X = build_feature_matrix(
        df.loc[indices],
        modality=best_config['modality'],
        embedding_model='all-mpnet-base-v2'
    )
    print(f"  Feature matrix: {X.shape}")
    
    # Build model
    params = json.loads(best_config['best_params'])
    model = build_model_from_params(best_config['model'], params)
    print(f"  Model params: {params}")
    
    # Run LOGO CV and collect predictions
    print(f"  Running LOGO CV...")
    pred_df = run_logo_with_predictions(
        X, labels, groups, indices, df, state, model
    )
    
    # Save
    output_file = output_dir / f"{state}_{window}_predictions.csv"
    pred_df.to_csv(output_file, index=False)
    
    # Quick summary
    accuracy = pred_df['correct'].mean()
    n_correct = pred_df['correct'].sum()
    n_total = len(pred_df)
    
    print(f"  Predictions saved: {output_file.name}")
    print(f"  Accuracy: {accuracy:.3f} ({n_correct}/{n_total})")
    
    # Error breakdown
    errors = pred_df[~pred_df['correct']]
    if len(errors) > 0:
        fp = errors[errors['true_label'] == 0]
        fn = errors[errors['true_label'] == 1]
        print(f"  Errors: {len(errors)} total (FP={len(fp)}, FN={len(fn)})")
    
    return pred_df


def main():
    parser = argparse.ArgumentParser(
        description="Re-run best models and save predictions"
    )
    parser.add_argument(
        "--window", default="all",
        help="Window size (5s, 10s, 20s, 30s, or 'all')"
    )
    parser.add_argument(
        "--states", nargs="+", default=None,
        help="Specific states to process (default: all)"
    )
    parser.add_argument(
        "--data-dir", default="data/merged",
        help="Directory with preprocessed CSVs"
    )
    parser.add_argument(
        "--results-dir", default="data/results_multimodal",
        help="Directory with Optuna results"
    )
    parser.add_argument(
        "--output-dir", default="data/predictions",
        help="Output directory for predictions"
    )
    
    args = parser.parse_args()
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / args.data_dir
    results_dir = base_dir / args.results_dir
    output_dir = base_dir / args.output_dir
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print(f"Data dir: {data_dir}")
    print(f"Results dir: {results_dir}")
    print(f"Output dir: {output_dir}")
    
    # Determine which windows to process
    if args.window == "all":
        windows = ["5s", "10s", "20s", "30s"]
    else:
        windows = [args.window]
    
    # For each window, load results and find best config per state
    all_predictions = []
    
    for window in windows:
        results_file = results_dir / f"multimodal_optuna_{window}_results.csv"
        
        if not results_file.exists():
            print(f"\nWARNING: Results file not found: {results_file}")
            continue
        
        print(f"\n{'='*70}")
        print(f"Processing window: {window}")
        print(f"{'='*70}")
        
        # Load results
        results_df = pd.read_csv(results_file)
        
        # Find best config per state (highest AUROC)
        best_idx = results_df.groupby('state')['auroc_mean'].idxmax()
        best_configs = results_df.loc[best_idx]
        
        # Filter by requested states if specified
        if args.states:
            best_configs = best_configs[best_configs['state'].isin(args.states)]
        
        # Process each state
        for _, config in best_configs.iterrows():
            pred_df = process_state_window(
                state=config['state'],
                window=window,
                best_config=config.to_dict(),
                data_dir=data_dir,
                output_dir=output_dir,
            )
            
            if pred_df is not None:
                pred_df['window'] = window
                pred_df['modality'] = config['modality']
                pred_df['model'] = config['model']
                all_predictions.append(pred_df)
    
    # Save combined predictions
    if all_predictions:
        combined = pd.concat(all_predictions, ignore_index=True)
        combined_file = output_dir / "all_best_predictions.csv"
        combined.to_csv(combined_file, index=False)
        print(f"\n{'='*70}")
        print(f"All predictions saved: {combined_file}")
        print(f"Total predictions: {len(combined)}")
        print(f"Overall accuracy: {combined['correct'].mean():.3f}")
        print(f"{'='*70}")


if __name__ == "__main__":
    main()
