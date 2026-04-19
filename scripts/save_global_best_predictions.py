"""
Re-run the globally best model for each state and save detailed predictions.

This script:
1. Reads ALL Optuna results files to find the absolute best config per state
2. Re-trains only that one best model using LOGO CV
3. Saves predictions with full metadata for error analysis

Usage:
    python save_global_best_predictions.py
    python save_global_best_predictions.py --states Frustrated Optimistic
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
    
    return np.hstack(features)


def build_model_from_params(model_type: str, params_dict: Dict) -> object:
    """Instantiate a model from saved hyperparameters."""
    params = json.loads(params_dict) if isinstance(params_dict, str) else params_dict
    
    if model_type == 'LogisticRegression':
        return LogisticRegression(
            C=params['lr_C'],
            penalty=params['lr_penalty'],
            solver='saga' if params['lr_penalty'] == 'l1' else 'lbfgs',
            max_iter=2000,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
        )
    elif model_type == 'RandomForest':
        return RandomForestClassifier(
            n_estimators=params['rf_n_estimators'],
            max_depth=params.get('rf_max_depth'),
            min_samples_split=params['rf_min_samples_split'],
            min_samples_leaf=params['rf_min_samples_leaf'],
            max_features=params.get('rf_max_features'),
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
        )
    elif model_type == 'SVM':
        return SVC(
            C=params['svm_C'],
            kernel=params['svm_kernel'],
            gamma=params.get('svm_gamma', 'scale'),
            degree=params.get('svm_degree', 3),
            probability=True,
            random_state=42,
            class_weight='balanced',
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def build_binary_dataset(df: pd.DataFrame, target_state: str,
                         seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build balanced binary dataset."""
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


def run_logo_with_predictions(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                               indices: np.ndarray, df: pd.DataFrame,
                               model, state: str) -> pd.DataFrame:
    """Run LOGO CV and save all predictions."""
    logo = LeaveOneGroupOut()
    predictions = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        g_te = groups[test_idx]
        
        # Skip folds with only one class in training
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
        
        # Save predictions with metadata
        for i, idx_in_test in enumerate(test_idx):
            global_idx = indices[idx_in_test]
            row = df.loc[global_idx]
            
            predictions.append({
                'state': state,
                'fold': fold_idx,
                'held_out_group': g_te[0],
                'true_label': int(y_te[i]),
                'predicted_label': int(y_pred[i]),
                'predicted_prob': float(y_prob[i]),
                'correct': int(y_te[i]) == int(y_pred[i]),
                'global_index': int(global_idx),
                'participantID': row['participantID'],
                'groupID': row['groupID'],
                'startTime': row['startTime'],
                'endTime': row['endTime'],
                'transcript': row['transcript'],
            })
    
    return pd.DataFrame(predictions)


def process_state_config(state: str, window: str, config: Dict,
                        data_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Process one state with its best configuration."""
    
    print(f"\n{state} ({window}, {config['modality']}, {config['model']})")
    print(f"  Expected AUROC: {config['auroc_mean']:.3f}")
    
    # Load data
    data_file = data_dir / f"reports_agg_{window}_windows_transcripts_openface_preprocessed.csv"
    if not data_file.exists():
        print(f"  ERROR: Data file not found: {data_file}")
        return None
    
    df = pd.read_csv(data_file, low_memory=False)
    
    # Check for labels column
    if 'labels' not in df.columns:
        if 'label1' in df.columns:
            df['labels'] = df['label1']
        else:
            print(f"  ERROR: No 'labels' or 'label1' column found")
            return None
    
    print(f"  Loaded {len(df)} samples")
    
    # Build features
    print(f"  Building features for modality: {config['modality']}")
    X_full = build_feature_matrix(df, config['modality'])
    
    # Build binary dataset
    indices, y, groups = build_binary_dataset(df, state)
    X = X_full[indices]
    
    print(f"  Binary dataset: {len(y)} samples ({int(y.sum())} positive, {int((1-y).sum())} negative)")
    print(f"  Feature shape: {X.shape}")
    
    # Build model
    model = build_model_from_params(config['model'], config['best_params'])
    
    # Run LOGO and collect predictions
    pred_df = run_logo_with_predictions(X, y, groups, indices, df, model, state)
    
    if pred_df is not None and len(pred_df) > 0:
        # Save individual state predictions
        output_file = output_dir / f"{state}_{window}_predictions.csv"
        pred_df.to_csv(output_file, index=False)
        
        # Print summary
        accuracy = pred_df['correct'].mean()
        n_pos = (pred_df['true_label'] == 1).sum()
        n_neg = (pred_df['true_label'] == 0).sum()
        tp = ((pred_df['true_label'] == 1) & (pred_df['predicted_label'] == 1)).sum()
        fp = ((pred_df['true_label'] == 0) & (pred_df['predicted_label'] == 1)).sum()
        tn = ((pred_df['true_label'] == 0) & (pred_df['predicted_label'] == 0)).sum()
        fn = ((pred_df['true_label'] == 1) & (pred_df['predicted_label'] == 0)).sum()
        
        print(f"  Results:")
        print(f"    Accuracy: {accuracy:.3f} ({pred_df['correct'].sum()}/{len(pred_df)})")
        print(f"    TP={tp}, FP={fp}, TN={tn}, FN={fn}")
        print(f"  Saved: {output_file}")
    
    return pred_df


def main():
    parser = argparse.ArgumentParser(
        description="Re-run globally best models and save predictions"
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
        "--output-dir", default="data/predictions_global_best",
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
    
    # Load ALL window results and find global best per state
    print("\n" + "="*70)
    print("Finding globally best configuration per state")
    print("="*70)
    
    all_results = []
    for window in ["5s", "10s", "20s", "30s"]:
        results_file = results_dir / f"multimodal_optuna_{window}_results.csv"
        if results_file.exists():
            df = pd.read_csv(results_file)
            df['window'] = window
            all_results.append(df)
            print(f"Loaded {window}: {len(df)} configurations")
    
    if not all_results:
        print("ERROR: No results files found!")
        return
    
    # Combine all results
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # Find global best per state (highest AUROC across all windows)
    best_idx = combined_results.groupby('state')['auroc_mean'].idxmax()
    best_configs = combined_results.loc[best_idx].copy()
    
    # Filter by requested states if specified
    if args.states:
        best_configs = best_configs[best_configs['state'].isin(args.states)]
    
    print("\nGlobal best configurations:")
    for _, config in best_configs.iterrows():
        print(f"  {config['state']:12s}: {config['window']} | {config['modality']:20s} | {config['model']:18s} | AUROC={config['auroc_mean']:.3f}")
    
    # Process each state with its best config
    print("\n" + "="*70)
    print("Processing states with best configurations")
    print("="*70)
    
    all_predictions = []
    
    for _, config in best_configs.iterrows():
        pred_df = process_state_config(
            state=config['state'],
            window=config['window'],
            config=config.to_dict(),
            data_dir=data_dir,
            output_dir=output_dir,
        )
        
        if pred_df is not None:
            pred_df['window'] = config['window']
            pred_df['modality'] = config['modality']
            pred_df['model'] = config['model']
            pred_df['expected_auroc'] = config['auroc_mean']
            all_predictions.append(pred_df)
    
    # Save combined predictions
    if all_predictions:
        combined = pd.concat(all_predictions, ignore_index=True)
        combined_file = output_dir / "all_global_best_predictions.csv"
        combined.to_csv(combined_file, index=False)
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"All predictions saved: {combined_file}")
        print(f"Total predictions: {len(combined)}")
        print(f"Overall accuracy: {combined['correct'].mean():.3f}")
        print("\nPer-state accuracy:")
        state_accuracy = combined.groupby('state')['correct'].agg(['mean', 'sum', 'count'])
        state_accuracy.columns = ['accuracy', 'correct', 'total']
        print(state_accuracy.to_string())
        print("="*70)


if __name__ == "__main__":
    main()
