"""
Multimodal binary one-vs-rest classification for cognitive-affective state detection.

For each target state, trains a binary classifier:
  Positive = samples labeled with that state (labels)
  Negative = randomly sampled unlabeled (no-state) windows, balanced 1:1

Features: 
  - Prosodic (eGeMAPS)
  - Transcript (SentenceTransformer embeddings)
  - Face (OpenFace embeddings + AU features)
  
Ablation: Single modality, 2-modality combos, 3-modality (all)

Models:   Logistic Regression, Random Forest, SVM
Eval:     AUROC with Leave-One-Group-Out CV
          Multiple resampling seeds to reduce variance from negative sampling
          Per-group AUROC breakdown to diagnose generalization issues

Usage:
    python multimodal_binary_works.py data.csv
    python multimodal_binary_works.py data.csv --seeds 10
    python multimodal_binary_works.py data.csv --states Confused Curious Optimistic
"""

import pandas as pd
import numpy as np
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from itertools import combinations

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sentence_transformers import SentenceTransformer

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────

PROSODIC_KEYWORDS = [
    'F0', 'loudness', 'spectral', 'mfcc', 'jitter', 'shimmer',
    'HNR', 'logRel', 'frequency', 'bandwidth', 'amplitude',
    'alpha', 'hammarberg', 'slope', 'Voiced', 'Unvoiced',
    'equivalentSoundLevel', 'Peaks'
]


def get_prosodic_columns(df: pd.DataFrame) -> List[str]:
    """Identify prosodic feature columns by keyword matching."""
    return [col for col in df.columns
            if any(kw in col for kw in PROSODIC_KEYWORDS)
            and not col.startswith('openface')]  # Exclude openface cols


def get_openface_columns(df: pd.DataFrame) -> List[str]:
    """Identify OpenFace feature columns (embeddings + AUs)."""
    return [col for col in df.columns if col.startswith('openface')]


def get_prosodic_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract prosodic features, imputing NaNs with column means."""
    cols = get_prosodic_columns(df)
    features = df[cols].values.astype(np.float64)

    # Impute NaN with column mean
    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0  # Fallback if entire column is NaN
        else:
            features[mask, i] = col_means[i]

    print(f"  Prosodic features: {features.shape[1]} columns")
    return features, cols


def get_face_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract OpenFace features, imputing NaNs with column means."""
    cols = get_openface_columns(df)
    features = df[cols].values.astype(np.float64)

    # Impute NaN with column mean
    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0  # Fallback if entire column is NaN
        else:
            features[mask, i] = col_means[i]

    print(f"  Face features: {features.shape[1]} columns")
    return features, cols


def get_sentence_embeddings(texts: List[str],
                            model_name: str = 'all-mpnet-base-v2',
                            batch_size: int = 64) -> np.ndarray:
    """
    Extract sentence embeddings using a SentenceTransformer model.
    Unlike BERT [CLS], these models are trained for meaningful sentence-level
    representations via contrastive learning.

    Recommended models:
        - all-mpnet-base-v2   (768d, best quality)
        - all-MiniLM-L6-v2   (384d, faster, still strong)

    Returns array of shape (n_samples, embedding_dim).
    """
    print(f"  Loading SentenceTransformer: {model_name}")
    model = SentenceTransformer(model_name)

    # Handle None/NaN
    clean_texts = [str(t) if pd.notna(t) else "" for t in texts]

    print(f"  Encoding {len(clean_texts)} texts...")
    embeddings = model.encode(
        clean_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"  Transcript embeddings: {embeddings.shape}")
    return embeddings


# ─────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────

def build_binary_dataset(df: pd.DataFrame,
                         target_state: str,
                         rng: np.random.Generator
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a balanced binary dataset for one target state.

    Positives: rows where labels == target_state
    Negatives: randomly sampled from all other rows (any label != target_state), 1:1 ratio

    Returns:
        indices: row indices into df for the selected samples
        labels:  binary labels (1 = target state, 0 = other)
        groups:  groupID for each selected sample
    """
    pos_mask = df['labels'] == target_state
    neg_pool_mask = ~pos_mask  # Everything not positive is a valid negative

    pos_idx = df.index[pos_mask].values
    neg_pool_idx = df.index[neg_pool_mask].values

    n_pos = len(pos_idx)

    # Sample negatives 1:1
    neg_idx = rng.choice(neg_pool_idx, size=min(n_pos, len(neg_pool_idx)),
                         replace=False)

    indices = np.concatenate([pos_idx, neg_idx])
    labels = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))])
    groups = df.loc[indices, 'groupID'].values

    return indices, labels, groups


# ─────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────

def get_models() -> Dict[str, object]:
    """Binary classifiers to evaluate."""
    return {
        'LogisticRegression': LogisticRegression(
            max_iter=1000, random_state=42, class_weight='balanced'
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1,
            class_weight='balanced'
        ),
        'SVM': SVC(
            kernel='rbf', probability=True, random_state=42,
            class_weight='balanced'
        ),
    }


# ─────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_logo_binary(X: np.ndarray, y: np.ndarray,
                         groups: np.ndarray,
                         model) -> Dict[str, object]:
    """
    Leave-One-Group-Out CV for a binary classifier.
    Returns overall metrics + per-group AUROC breakdown.
    """
    logo = LeaveOneGroupOut()
    all_y_true, all_y_prob, all_y_pred = [], [], []
    all_groups_test = []
    per_group_auroc = {}

    for train_idx, test_idx in logo.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        g_te = groups[test_idx]

        # Skip folds where training set has only one class
        if len(np.unique(y_tr)) < 2:
            group_id = g_te[0]
            per_group_auroc[group_id] = np.nan
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        model.fit(X_tr, y_tr)

        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = model.predict(X_te)

        all_y_true.append(y_te)
        all_y_prob.append(y_prob)
        all_y_pred.append(y_pred)
        all_groups_test.append(g_te)

        # Per-group AUROC for this fold (fold = one held-out group)
        group_id = g_te[0]  # all same group in LOGO
        if len(np.unique(y_te)) > 1:
            per_group_auroc[group_id] = roc_auc_score(y_te, y_prob)
        else:
            per_group_auroc[group_id] = np.nan

    # Handle case where all folds were skipped
    if len(all_y_true) == 0:
        return {
            'auroc': np.nan,
            'f1': np.nan,
            'precision': np.nan,
            'recall': np.nan,
            'per_group_auroc': per_group_auroc,
        }

    y_true = np.concatenate(all_y_true)
    y_prob = np.concatenate(all_y_prob)
    y_pred = np.concatenate(all_y_pred)

    # Overall AUROC
    if len(np.unique(y_true)) > 1:
        auroc = roc_auc_score(y_true, y_prob)
    else:
        auroc = np.nan

    return {
        'auroc': auroc,
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'per_group_auroc': per_group_auroc,
    }


# ─────────────────────────────────────────────────────────────
# Feature combination utilities
# ─────────────────────────────────────────────────────────────

def get_modality_combinations() -> List[Tuple[str, ...]]:
    """
    Generate all ablation combinations:
    - Single modalities (3)
    - Two-modality combos (3)
    - Three-modality combo (1)
    Total: 7 configurations
    """
    modalities = ['prosodic', 'transcript', 'face']
    combos = []
    
    # Single modalities
    for m in modalities:
        combos.append((m,))
    
    # Two-modality combinations
    for combo in combinations(modalities, 2):
        combos.append(combo)
    
    # All three
    combos.append(tuple(modalities))
    
    return combos


def combo_to_name(combo: Tuple[str, ...]) -> str:
    """Convert modality tuple to readable name."""
    if len(combo) == 1:
        return combo[0]
    elif len(combo) == 3:
        return 'all'
    else:
        return '+'.join(combo)


# ─────────────────────────────────────────────────────────────
# Main experiment loop
# ─────────────────────────────────────────────────────────────

def precompute_features(df: pd.DataFrame,
                        bert_model: str) -> Dict[str, np.ndarray]:
    """
    Precompute all feature matrices once over the full dataframe.
    Returns dict mapping modality_name -> (n_samples, n_features) array.
    """
    features = {}

    # Prosodic features
    feats, _ = get_prosodic_features(df)
    features['prosodic'] = feats

    # Transcript embeddings
    emb = get_sentence_embeddings(df['transcript'].tolist(),
                                  model_name=bert_model)
    features['transcript'] = emb

    # Face features
    face_feats, _ = get_face_features(df)
    features['face'] = face_feats

    return features


def run_experiments(df: pd.DataFrame,
                    bert_model: str = 'all-mpnet-base-v2',
                    target_states: Optional[List[str]] = None,
                    n_seeds: int = 5) -> pd.DataFrame:
    """
    Run binary one-vs-rest experiments for each target state.

    For each state × modality_combo × model × seed:
      1. Sample balanced binary dataset (pos = state, neg = unlabeled)
      2. Run LOGO CV
      3. Record metrics

    Final results are averaged across seeds.
    """
    print("=" * 70)
    print("Multimodal Binary One-vs-Rest Affect Classification")
    print("=" * 70)

    # Determine target states (filter out states with too few samples)
    MIN_SAMPLES = 10  # Minimum positive samples for meaningful LOGO CV
    all_states = df['labels'].value_counts()
    if target_states is None:
        target_states = [s for s in all_states.index if all_states[s] >= MIN_SAMPLES]
        skipped = [s for s in all_states.index if all_states[s] < MIN_SAMPLES]
        if skipped:
            print(f"\nSkipping states with <{MIN_SAMPLES} samples: {skipped}")

    print(f"\nTarget states: {target_states}")
    print(f"Resampling seeds: {n_seeds}")
    for state in target_states:
        print(f"  {state}: {all_states[state]} positive samples")
    print(f"Unlabeled pool: {df['labels'].isna().sum()} samples")

    # Precompute features on the full dataframe
    print("\nPrecomputing features...")
    base_features = precompute_features(df, bert_model)

    # Get all modality combinations for ablation
    modality_combos = get_modality_combinations()
    print(f"\nModality ablation ({len(modality_combos)} configs):")
    for combo in modality_combos:
        combo_name = combo_to_name(combo)
        dims = sum(base_features[m].shape[1] for m in combo)
        print(f"  {combo_name}: {dims} features")

    models_dict = get_models()
    results = []

    for state in target_states:
        print(f"\n{'─' * 60}")
        print(f"State: {state} (n={all_states[state]})")
        print(f"{'─' * 60}")

        for combo in modality_combos:
            combo_name = combo_to_name(combo)
            
            # Concatenate features for this combination
            X_full = np.hstack([base_features[m] for m in combo])

            for model_name in models_dict:
                seed_metrics = []
                seed_per_group = []

                for seed in range(n_seeds):
                    rng = np.random.default_rng(seed)
                    indices, y, groups = build_binary_dataset(df, state, rng)

                    X = X_full[indices]

                    # Fresh model instance each time
                    model = get_models()[model_name]

                    metrics = evaluate_logo_binary(X, y, groups, model)
                    seed_metrics.append(metrics)
                    seed_per_group.append(metrics['per_group_auroc'])

                # Average across seeds
                scalar_keys = ['auroc', 'f1', 'precision', 'recall']
                avg = {k: np.nanmean([m[k] for m in seed_metrics])
                       for k in scalar_keys}
                std = {k: np.nanstd([m[k] for m in seed_metrics])
                       for k in scalar_keys}

                # Average per-group AUROC across seeds
                all_group_ids = sorted(set().union(
                    *[pg.keys() for pg in seed_per_group]))
                avg_per_group = {}
                for gid in all_group_ids:
                    vals = [pg[gid] for pg in seed_per_group if gid in pg]
                    avg_per_group[gid] = np.nanmean(vals)

                result_row = {
                    'state': state,
                    'n_positive': all_states[state],
                    'modality': combo_name,
                    'n_modalities': len(combo),
                    'model': model_name,
                    'auroc_mean': avg['auroc'],
                    'auroc_std': std['auroc'],
                    'f1_mean': avg['f1'],
                    'f1_std': std['f1'],
                    'precision_mean': avg['precision'],
                    'precision_std': std['precision'],
                    'recall_mean': avg['recall'],
                    'recall_std': std['recall'],
                }
                # Add per-group columns
                for gid in all_group_ids:
                    result_row[f'auroc_group_{gid}'] = avg_per_group[gid]

                results.append(result_row)

                # Console output
                group_str = "  ".join(
                    f"G{gid}={avg_per_group[gid]:.2f}"
                    if not np.isnan(avg_per_group[gid]) else f"G{gid}=n/a"
                    for gid in all_group_ids
                )
                print(f"  {combo_name:20s} | {model_name:20s} | "
                      f"AUROC={avg['auroc']:.3f}±{std['auroc']:.3f}  "
                      f"F1={avg['f1']:.3f}±{std['f1']:.3f}")
                print(f"  {'':20s} | {'per-group':20s} | {group_str}")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multimodal binary one-vs-rest cognitive-affective state classification"
    )
    parser.add_argument("input_file", help="Path to merged CSV with openface features")
    parser.add_argument(
        "--states", nargs='+', default=None,
        help="Target states to classify (default: all states in data)"
    )
    parser.add_argument(
        "--seeds", type=int, default=5,
        help="Number of negative resampling seeds (default: 5)"
    )
    parser.add_argument(
        "--embedding-model", default='all-mpnet-base-v2',
        help="SentenceTransformer model for transcript embeddings "
             "(default: all-mpnet-base-v2, alt: all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output CSV path (default: auto-generated in results_multimodal/)"
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading: {args.input_file}")
    df = pd.read_csv(args.input_file, low_memory=False)
    print(f"Loaded {len(df)} samples "
          f"({df['labels'].notna().sum()} labeled, "
          f"{df['labels'].isna().sum()} unlabeled)")

    # Check for openface columns
    openface_cols = [c for c in df.columns if c.startswith('openface')]
    if len(openface_cols) == 0:
        raise ValueError("No OpenFace columns found! Use merged data with face features.")
    print(f"Found {len(openface_cols)} OpenFace feature columns")

    # Run
    results_df = run_experiments(
        df,
        bert_model=args.embedding_model,
        target_states=args.states,
        n_seeds=args.seeds,
    )

    # Save
    if args.output is None:
        p = Path(args.input_file)
        
        # Extract window size from filename (e.g., "10s", "5s", "20s")
        window_size = "unknown"
        for part in p.stem.split('_'):
            if part.endswith('s') and part[:-1].isdigit():
                window_size = part
                break
        
        # Create results folder for multimodal experiments
        results_dir = p.parent.parent / "results_multimodal"
        results_dir.mkdir(exist_ok=True)
        
        # Descriptive filename
        output_path = results_dir / f"multimodal_binary_{window_size}_results.csv"
    else:
        output_path = Path(args.output)

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY (AUROC mean across resampling seeds)")
    print("=" * 70)
    
    # Pivot by modality and model
    pivot = results_df.pivot_table(
        index=['state', 'modality'],
        columns='model',
        values='auroc_mean',
        aggfunc='first'
    )
    print(pivot.to_string(float_format='{:.3f}'.format))

    # Best modality per state
    print("\n" + "=" * 70)
    print("BEST MODALITY PER STATE (highest AUROC)")
    print("=" * 70)
    idx_best = results_df.groupby('state')['auroc_mean'].idxmax()
    best_rows = results_df.loc[idx_best, 
                               ['state', 'modality', 'model', 'auroc_mean', 'f1_mean']]
    print(best_rows.to_string(index=False, float_format='{:.3f}'.format))

    # Per-group breakdown for best config per state
    group_cols = [c for c in results_df.columns if c.startswith('auroc_group_')]
    if group_cols:
        print("\n" + "=" * 70)
        print("PER-GROUP AUROC (best config per state)")
        print("=" * 70)
        best_rows_full = results_df.loc[idx_best,
                                        ['state', 'modality', 'model',
                                         'auroc_mean'] + group_cols]
        print(best_rows_full.to_string(index=False, float_format='{:.3f}'.format))


if __name__ == "__main__":
    main()
