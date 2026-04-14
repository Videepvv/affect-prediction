"""
Bootstrap confidence intervals for multimodal binary affect classification.

Handles multimodal results with face features:
  - prosodic, transcript, face
  - prosodic+transcript, prosodic+face, transcript+face, all

Usage:
    python bootstrap_ci_multimodal.py \
        --results data/results_multimodal/multimodal_binary_5s_results.csv \
                  data/results_multimodal/multimodal_binary_10s_results.csv \
                  data/results_multimodal/multimodal_binary_20s_results.csv \
                  data/results_multimodal/multimodal_binary_30s_results.csv \
        --data data/merged/reports_agg_5s_windows_transcripts_openface_preprocessed.csv \
               data/merged/reports_agg_10s_windows_transcripts_openface_preprocessed.csv \
               data/merged/reports_agg_20s_windows_transcripts_openface_preprocessed.csv \
               data/merged/reports_agg_30s_windows_transcripts_openface_preprocessed.csv \
        --best-only \
        --skip-permutation \
        -o results/bootstrap_ci_multimodal.csv
"""

import pandas as pd
import numpy as np
import argparse
import warnings
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    'LogisticRegression': (
        LogisticRegression,
        {'max_iter': 1000, 'random_state': 42, 'class_weight': 'balanced'}
    ),
    'RandomForest': (
        RandomForestClassifier,
        {'n_estimators': 200, 'random_state': 42, 'n_jobs': -1, 'class_weight': 'balanced'}
    ),
    'SVM': (
        SVC,
        {'kernel': 'rbf', 'probability': True, 'random_state': 42, 'class_weight': 'balanced'}
    ),
}


# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────

PROSODIC_KEYWORDS = [
    'F0', 'loudness', 'spectral', 'mfcc', 'jitter', 'shimmer',
    'HNR', 'logRel', 'frequency', 'bandwidth', 'amplitude',
    'alpha', 'hammarberg', 'slope', 'Voiced', 'Unvoiced',
    'equivalentSoundLevel', 'Peaks'
]

_st_model_cache = {}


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
    if len(cols) == 0:
        print("  WARNING: No OpenFace columns found!")
        return np.zeros((len(df), 1))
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
    global _st_model_cache
    if model_name not in _st_model_cache:
        print(f"  Loading SentenceTransformer: {model_name}")
        _st_model_cache[model_name] = SentenceTransformer(model_name)

    model = _st_model_cache[model_name]
    clean_texts = [str(t) if pd.notna(t) else "" for t in texts]
    return model.encode(clean_texts, batch_size=128, show_progress_bar=False,
                        convert_to_numpy=True)


def precompute_features(df: pd.DataFrame, needed_modalities: set,
                        embedding_model: str) -> Dict[str, np.ndarray]:
    """Compute feature arrays for all needed modalities."""
    features = {}
    
    # Check which base features are needed
    need_prosodic = any('prosodic' in m or m == 'all' for m in needed_modalities)
    need_transcript = any('transcript' in m or m == 'all' for m in needed_modalities)
    need_face = any('face' in m or m == 'all' for m in needed_modalities)

    if need_prosodic:
        features['prosodic'] = get_prosodic_features(df)
        print(f"    prosodic: {features['prosodic'].shape}")

    if need_transcript:
        features['transcript'] = get_sentence_embeddings(
            df['transcript'].tolist(), model_name=embedding_model)
        print(f"    transcript: {features['transcript'].shape}")

    if need_face:
        features['face'] = get_face_features(df)
        print(f"    face: {features['face'].shape}")

    # Build combined modalities
    if 'prosodic+transcript' in needed_modalities:
        features['prosodic+transcript'] = np.hstack([features['prosodic'], features['transcript']])
        print(f"    prosodic+transcript: {features['prosodic+transcript'].shape}")
    
    if 'prosodic+face' in needed_modalities:
        features['prosodic+face'] = np.hstack([features['prosodic'], features['face']])
        print(f"    prosodic+face: {features['prosodic+face'].shape}")
    
    if 'transcript+face' in needed_modalities:
        features['transcript+face'] = np.hstack([features['transcript'], features['face']])
        print(f"    transcript+face: {features['transcript+face'].shape}")
    
    if 'all' in needed_modalities:
        features['all'] = np.hstack([features['prosodic'], features['transcript'], features['face']])
        print(f"    all: {features['all'].shape}")

    return features


# ─────────────────────────────────────────────────────────────
# Data preparation (negatives = all non-target)
# ─────────────────────────────────────────────────────────────

def build_binary_dataset(df: pd.DataFrame, target_state: str,
                         rng: np.random.Generator
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos_mask = df['label1'] == target_state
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
# LOGO CV
# ─────────────────────────────────────────────────────────────

def logo_cv_predictions(X, y, groups, model_class, model_kwargs):
    logo = LeaveOneGroupOut()
    all_y_true, all_y_prob = [], []

    for train_idx, test_idx in logo.split(X, y, groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        model = model_class(**model_kwargs)
        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_te)[:, 1]

        all_y_true.append(y_te)
        all_y_prob.append(y_prob)

    return np.concatenate(all_y_true), np.concatenate(all_y_prob)


# ─────────────────────────────────────────────────────────────
# Bootstrap CI
# ─────────────────────────────────────────────────────────────

def bootstrap_auroc_ci(y_true, y_prob, n_bootstrap=2000, ci=95, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aurocs = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aurocs.append(roc_auc_score(yt, yp))

    aurocs = np.array(aurocs)
    lower = np.percentile(aurocs, (100 - ci) / 2)
    upper = np.percentile(aurocs, 100 - (100 - ci) / 2)
    return {
        'mean': np.mean(aurocs),
        'ci_lower': lower,
        'ci_upper': upper,
        'std': np.std(aurocs),
        'n_valid': len(aurocs),
    }


# ─────────────────────────────────────────────────────────────
# Permutation test
# ─────────────────────────────────────────────────────────────

def permutation_test_auroc(X, y, groups, model_class, model_kwargs,
                           observed_auroc, n_permutations=1000, seed=42):
    rng = np.random.default_rng(seed)
    null_aurocs = []

    for i in range(n_permutations):
        y_perm = rng.permutation(y)
        try:
            y_true_p, y_prob_p = logo_cv_predictions(
                X, y_perm, groups, model_class, model_kwargs)
            if len(np.unique(y_true_p)) > 1:
                null_aurocs.append(roc_auc_score(y_true_p, y_prob_p))
        except Exception:
            continue

        if (i + 1) % 100 == 0:
            print(f"        Permutation {i+1}/{n_permutations}")

    null_aurocs = np.array(null_aurocs)
    p_value = np.mean(null_aurocs >= observed_auroc) if len(null_aurocs) > 0 else np.nan

    return {
        'p_value': p_value,
        'null_mean': np.mean(null_aurocs) if len(null_aurocs) > 0 else np.nan,
        'null_std': np.std(null_aurocs) if len(null_aurocs) > 0 else np.nan,
        'n_valid': len(null_aurocs),
    }


# ─────────────────────────────────────────────────────────────
# Config detection from results
# ─────────────────────────────────────────────────────────────

def extract_window_size(filepath: str) -> str:
    stem = Path(filepath).stem
    match = re.search(r'(\d+)s', stem)
    if match:
        return f"{match.group(1)}s"
    return stem


def load_all_results(results_paths: List[str]) -> pd.DataFrame:
    dfs = []
    for path in results_paths:
        df = pd.read_csv(path)
        df['window_size'] = extract_window_size(path)
        df['results_file'] = path
        # Handle both old (feature_type) and new (modality) column names
        if 'modality' in df.columns:
            df['feature_type'] = df['modality']
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def get_best_configs(combined_results: pd.DataFrame,
                     target_states: Optional[List[str]] = None) -> Dict[str, Dict]:
    if target_states is not None:
        combined_results = combined_results[combined_results['state'].isin(target_states)]

    best_configs = {}
    for state in combined_results['state'].unique():
        sub = combined_results[combined_results['state'] == state]
        best_idx = sub['auroc_mean'].idxmax()
        best = sub.loc[best_idx]
        best_configs[state] = {
            'window_size': best['window_size'],
            'feature_type': best['feature_type'],
            'model': best['model'],
            'auroc_mean': best['auroc_mean'],
        }
    return best_configs


def get_per_window_best_configs(combined_results: pd.DataFrame,
                                target_states: Optional[List[str]] = None) -> List[Dict]:
    if target_states is not None:
        combined_results = combined_results[combined_results['state'].isin(target_states)]

    configs = []
    for state in combined_results['state'].unique():
        for ws in combined_results['window_size'].unique():
            sub = combined_results[(combined_results['state'] == state) &
                                   (combined_results['window_size'] == ws)]
            if len(sub) == 0:
                continue
            best_idx = sub['auroc_mean'].idxmax()
            best = sub.loc[best_idx]
            configs.append({
                'state': state,
                'window_size': ws,
                'feature_type': best['feature_type'],
                'model': best['model'],
                'auroc_mean': best['auroc_mean'],
            })
    return configs


# ─────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────

def run_bootstrap_for_config(df, features, state, feature_type, model_name,
                             n_seeds, n_bootstrap, n_permutations,
                             skip_permutation):
    model_class, model_kwargs = MODEL_REGISTRY[model_name]
    X_full = features[feature_type]

    all_y_true, all_y_prob = [], []
    seed_aurocs = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        indices, y, groups = build_binary_dataset(df, state, rng)
        X = X_full[indices]

        y_true, y_prob = logo_cv_predictions(X, y, groups, model_class, model_kwargs)
        auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
        seed_aurocs.append(auroc)
        all_y_true.append(y_true)
        all_y_prob.append(y_prob)

    observed_auroc = np.nanmean(seed_aurocs)

    pooled_yt = np.concatenate(all_y_true)
    pooled_yp = np.concatenate(all_y_prob)
    boot = bootstrap_auroc_ci(pooled_yt, pooled_yp, n_bootstrap=n_bootstrap)

    result = {
        'auroc_observed': observed_auroc,
        'auroc_seed_std': np.nanstd(seed_aurocs),
        'bootstrap_mean': boot['mean'],
        'bootstrap_std': boot['std'],
        'ci_lower_95': boot['ci_lower'],
        'ci_upper_95': boot['ci_upper'],
        'ci_excludes_0.5': boot['ci_lower'] > 0.5,
    }

    if not skip_permutation:
        rng = np.random.default_rng(0)
        indices, y, groups = build_binary_dataset(df, state, rng)
        X = X_full[indices]

        perm = permutation_test_auroc(
            X, y, groups, model_class, model_kwargs,
            observed_auroc=seed_aurocs[0],
            n_permutations=n_permutations,
        )
        result.update({
            'perm_p_value': perm['p_value'],
            'null_mean': perm['null_mean'],
            'null_std': perm['null_std'],
        })
    else:
        result.update({
            'perm_p_value': np.nan,
            'null_mean': np.nan,
            'null_std': np.nan,
        })

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Bootstrap CIs for multimodal affect classification."
    )
    parser.add_argument("--results", nargs='+', required=True,
                        help="Results CSV files (one per window size)")
    parser.add_argument("--data", nargs='+', required=True,
                        help="Data CSV files (one per window size)")
    parser.add_argument("--states", nargs='+', default=None,
                        help="States to test (default: all)")
    parser.add_argument("--best-only", action='store_true',
                        help="Only run the global best window per state")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--skip-permutation", action='store_true')
    parser.add_argument("--embedding-model", default='all-mpnet-base-v2')
    parser.add_argument("-o", "--output", default='bootstrap_ci_multimodal_results.csv')
    args = parser.parse_args()

    print("Loading results files...")
    combined_results = load_all_results(args.results)
    print(f"  Combined: {len(combined_results)} rows across "
          f"{combined_results['window_size'].nunique()} window sizes: "
          f"{sorted(combined_results['window_size'].unique())}")

    if args.best_only:
        best_configs = get_best_configs(combined_results, args.states)
        print("\nGlobal best config per state:")
        for state, cfg in sorted(best_configs.items()):
            print(f"  {state:12s}: AUROC={cfg['auroc_mean']:.3f} "
                  f"({cfg['window_size']}, {cfg['feature_type']}, {cfg['model']})")
        configs_to_run = [
            {'state': state, **cfg} for state, cfg in best_configs.items()
        ]
    else:
        configs_to_run = get_per_window_best_configs(combined_results, args.states)
        print(f"\nConfigs to run: {len(configs_to_run)} "
              f"(best modality+model per state x window)")

    # Build data file index
    data_index = {}
    for path in args.data:
        ws = extract_window_size(path)
        data_index[ws] = path
    print(f"\nData files: {data_index}")

    needed_windows = set(cfg['window_size'] for cfg in configs_to_run)
    missing = needed_windows - set(data_index.keys())
    if missing:
        print(f"\nERROR: Missing data files for windows: {missing}")
        return

    results = []
    window_cache = {}

    configs_to_run.sort(key=lambda c: (c['window_size'], c['state']))

    for cfg in configs_to_run:
        state = cfg['state']
        ws = cfg['window_size']
        feat_type = cfg['feature_type']
        model_name = cfg['model']

        if ws not in window_cache:
            print(f"\n{'═' * 60}")
            print(f"Loading data for {ws}: {data_index[ws]}")
            df = pd.read_csv(data_index[ws])
            print(f"  {len(df)} samples")

            ws_configs = [c for c in configs_to_run if c['window_size'] == ws]
            needed_mods = set(c['feature_type'] for c in ws_configs)
            print(f"  Precomputing features: {needed_mods}")
            feats = precompute_features(df, needed_mods, args.embedding_model)

            window_cache[ws] = {'df': df, 'features': feats}

        df = window_cache[ws]['df']
        features = window_cache[ws]['features']

        print(f"\n  {state} @ {ws} ({feat_type}, {model_name}) "
              f"[results AUROC={cfg['auroc_mean']:.3f}]")

        result = run_bootstrap_for_config(
            df, features, state, feat_type, model_name,
            n_seeds=args.seeds,
            n_bootstrap=args.n_bootstrap,
            n_permutations=args.n_permutations,
            skip_permutation=args.skip_permutation,
        )

        result_row = {
            'state': state,
            'window_size': ws,
            'feature_type': feat_type,
            'model': model_name,
            'results_auroc': cfg['auroc_mean'],
            **result,
        }
        results.append(result_row)

        above = "YES" if result['ci_excludes_0.5'] else "NO"
        p_str = f"p={result['perm_p_value']:.4f}" if not np.isnan(result['perm_p_value']) else "p=---"
        print(f"    AUROC={result['auroc_observed']:.3f} "
              f"[{result['ci_lower_95']:.3f}, {result['ci_upper_95']:.3f}] "
              f"CI>0.5: {above}  {p_str}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(args.output, index=False)
    print(f"\nResults saved to: {args.output}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'State':12s} | {'Window':6s} | {'Modality':20s} | {'AUROC':6s} | "
          f"{'95% CI':17s} | {'>0.5':4s} | {'p-value':8s}")
    print("-" * 85)
    for _, row in results_df.sort_values(['state', 'window_size']).iterrows():
        above = "YES" if row['ci_excludes_0.5'] else "NO"
        p_str = f"{row['perm_p_value']:.4f}" if not np.isnan(row['perm_p_value']) else "---"
        print(f"{row['state']:12s} | {row['window_size']:6s} | "
              f"{row['feature_type']:20s} | {row['auroc_observed']:.3f}  | "
              f"[{row['ci_lower_95']:.3f}, {row['ci_upper_95']:.3f}] | "
              f"{above:4s} | {p_str}")

    print("\n" + "=" * 80)
    print("BEST PER STATE")
    print("=" * 80)
    for state in sorted(results_df['state'].unique()):
        sub = results_df[results_df['state'] == state]
        best = sub.loc[sub['auroc_observed'].idxmax()]
        above = "YES" if best['ci_excludes_0.5'] else "NO"
        p_str = f"p={best['perm_p_value']:.4f}" if not np.isnan(best['perm_p_value']) else ""
        print(f"  {state:12s}: {best['auroc_observed']:.3f} "
              f"[{best['ci_lower_95']:.3f}, {best['ci_upper_95']:.3f}] "
              f"CI>0.5: {above}  {p_str}  "
              f"({best['window_size']}, {best['feature_type']}, {best['model']})")


if __name__ == "__main__":
    main()
