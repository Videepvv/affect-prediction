"""
Multimodal binary one-vs-rest classification with Optuna hyperparameter optimization.

For each target state, trains a binary classifier:
  Positive = samples labeled with that state (labels)
  Negative = randomly sampled unlabeled (no-state) windows, balanced 1:1

Features:
  - Prosodic (eGeMAPS)
  - Transcript (SentenceTransformer embeddings)
  - Face (OpenFace embeddings + AU features, or HSEmotion embeddings)

Face model is controlled by the face_model variable at the top of this file.
  - 'openface3'  : uses openface_* columns (pass non-hsemotion CSV)
  - 'hsemotion'  : uses hsemotion_emb_* columns (pass _hsemotion CSV)

Ablation: Single modality, 2-modality combos, 3-modality (all)

Models:   Logistic Regression, Random Forest, SVM (with hyperparameter tuning)
Eval:     AUROC with Leave-One-Group-Out CV
          Optuna TPE sampler for Bayesian optimization
          Parallel trials for efficient search

Usage:
    python hsemotion_tps_optuna.py data.csv
    python hsemotion_tps_optuna.py data.csv --n-trials 100
    python hsemotion_tps_optuna.py data.csv --n-jobs 64
    python hsemotion_tps_optuna.py data.csv --states Confused Curious Optimistic
"""

# ─────────────────────────────────────────────────────────────
# Face model selection: 'openface3' or 'hsemotion'
# ─────────────────────────────────────────────────────────────
face_model = 'openface3'

import pandas as pd
import numpy as np
import argparse
import warnings
import json
import optuna
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from itertools import combinations
from functools import partial

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sentence_transformers import SentenceTransformer

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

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
            and not col.startswith('openface')
            and not col.startswith('hsemotion_emb_')]


def get_openface_columns(df: pd.DataFrame) -> List[str]:
    """Identify OpenFace feature columns (embeddings + AUs)."""
    return [col for col in df.columns if col.startswith('openface')]


def get_hsemotion_columns(df: pd.DataFrame) -> List[str]:
    """Identify HSEmotion embedding columns."""
    return [col for col in df.columns if col.startswith('hsemotion_emb_')]


def get_prosodic_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract prosodic features, imputing NaNs with column means."""
    cols = get_prosodic_columns(df)
    features = df[cols].values.astype(np.float64)

    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0
        else:
            features[mask, i] = col_means[i]

    print(f"  Prosodic features: {features.shape[1]} columns")
    return features, cols


def get_face_features(df: pd.DataFrame, fmodel: str) -> Tuple[np.ndarray, List[str]]:
    """Extract face features using the specified model's columns."""
    if fmodel == 'hsemotion':
        cols = get_hsemotion_columns(df)
    else:
        cols = get_openface_columns(df)

    features = df[cols].values.astype(np.float64)

    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0
        else:
            features[mask, i] = col_means[i]

    print(f"  Face features ({fmodel}): {features.shape[1]} columns")
    return features, cols


def get_sentence_embeddings(texts: List[str],
                            model_name: str = 'all-mpnet-base-v2',
                            batch_size: int = 64) -> np.ndarray:
    """
    Extract sentence embeddings using a SentenceTransformer model.
    """
    print(f"  Loading SentenceTransformer: {model_name}")
    model = SentenceTransformer(model_name)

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
# Hyperparameter search spaces
# ─────────────────────────────────────────────────────────────

def suggest_logistic_regression(trial: optuna.Trial) -> LogisticRegression:
    """Suggest hyperparameters for Logistic Regression."""
    C = trial.suggest_float('lr_C', 1e-4, 100.0, log=True)
    penalty = trial.suggest_categorical('lr_penalty', ['l1', 'l2'])
    solver = 'saga' if penalty == 'l1' else 'lbfgs'

    return LogisticRegression(
        C=C,
        penalty=penalty,
        solver=solver,
        max_iter=2000,
        random_state=42,
        class_weight='balanced',
        n_jobs=1,
    )


def suggest_random_forest(trial: optuna.Trial) -> RandomForestClassifier:
    """Suggest hyperparameters for Random Forest."""
    n_estimators = trial.suggest_int('rf_n_estimators', 50, 500, step=50)
    max_depth = trial.suggest_int('rf_max_depth', 3, 30)
    min_samples_split = trial.suggest_int('rf_min_samples_split', 2, 20)
    min_samples_leaf = trial.suggest_int('rf_min_samples_leaf', 1, 10)
    max_features = trial.suggest_categorical('rf_max_features', ['sqrt', 'log2', None])

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=42,
        class_weight='balanced',
        n_jobs=1,
    )


def suggest_svm(trial: optuna.Trial) -> SVC:
    """Suggest hyperparameters for SVM."""
    C = trial.suggest_float('svm_C', 1e-3, 100.0, log=True)
    kernel = trial.suggest_categorical('svm_kernel', ['rbf', 'linear', 'poly'])

    params = {
        'C': C,
        'kernel': kernel,
        'probability': True,
        'random_state': 42,
        'class_weight': 'balanced',
    }

    if kernel == 'rbf':
        params['gamma'] = trial.suggest_categorical('svm_gamma', ['scale', 'auto'])
    elif kernel == 'poly':
        params['degree'] = trial.suggest_int('svm_degree', 2, 5)
        params['gamma'] = trial.suggest_categorical('svm_gamma_poly', ['scale', 'auto'])

    return SVC(**params)


MODEL_SUGGESTORS = {
    'LogisticRegression': suggest_logistic_regression,
    'RandomForest': suggest_random_forest,
    'SVM': suggest_svm,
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

        group_id = g_te[0]
        if len(np.unique(y_te)) > 1:
            per_group_auroc[group_id] = roc_auc_score(y_te, y_prob)
        else:
            per_group_auroc[group_id] = np.nan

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
# Optuna objective function
# ─────────────────────────────────────────────────────────────

def create_objective(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     model_name: str, n_seeds: int = 3):
    """
    Create an Optuna objective function for a given dataset and model type.

    The objective averages AUROC across multiple negative resampling seeds
    to reduce variance.
    """
    def objective(trial: optuna.Trial) -> float:
        model_suggestor = MODEL_SUGGESTORS[model_name]

        auroc_scores = []
        for seed in range(n_seeds):
            model = model_suggestor(trial)
            metrics = evaluate_logo_binary(X, y, groups, model)

            if not np.isnan(metrics['auroc']):
                auroc_scores.append(metrics['auroc'])

        if len(auroc_scores) == 0:
            return 0.0

        return np.mean(auroc_scores)

    return objective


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

    for m in modalities:
        combos.append((m,))

    for combo in combinations(modalities, 2):
        combos.append(combo)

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
# Main experiment loop with Optuna
# ─────────────────────────────────────────────────────────────

def precompute_features(df: pd.DataFrame,
                        bert_model: str,
                        fmodel: str) -> Dict[str, np.ndarray]:
    """
    Precompute all feature matrices once over the full dataframe.
    Returns dict mapping modality_name -> (n_samples, n_features) array.
    """
    features = {}

    feats, _ = get_prosodic_features(df)
    features['prosodic'] = feats

    emb = get_sentence_embeddings(df['transcript'].tolist(),
                                  model_name=bert_model)
    features['transcript'] = emb

    face_feats, _ = get_face_features(df, fmodel)
    features['face'] = face_feats

    return features


def run_optuna_search(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      model_name: str, n_trials: int, n_jobs: int,
                      n_seeds: int = 3, timeout: Optional[int] = None,
                      study_name: str = "study") -> Tuple[Dict, float]:
    """
    Run Optuna hyperparameter search for a single configuration.

    Returns:
        best_params: dict of best hyperparameters
        best_auroc: best AUROC achieved
    """
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        study_name=study_name,
    )

    objective = create_objective(X, y, groups, model_name, n_seeds=n_seeds)

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=n_jobs,
        timeout=timeout,
        show_progress_bar=False,
    )

    return study.best_params, study.best_value


def final_evaluation(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     model_name: str, best_params: Dict,
                     n_seeds: int = 5) -> Dict:
    """
    Final evaluation with best hyperparameters across multiple seeds.
    Returns detailed metrics including per-group AUROC.
    """
    def create_model_from_params(model_name: str, params: Dict):
        if model_name == 'LogisticRegression':
            penalty = params.get('lr_penalty', 'l2')
            solver = 'saga' if penalty == 'l1' else 'lbfgs'
            return LogisticRegression(
                C=params.get('lr_C', 1.0),
                penalty=penalty,
                solver=solver,
                max_iter=2000,
                random_state=42,
                class_weight='balanced',
            )
        elif model_name == 'RandomForest':
            return RandomForestClassifier(
                n_estimators=params.get('rf_n_estimators', 100),
                max_depth=params.get('rf_max_depth', 10),
                min_samples_split=params.get('rf_min_samples_split', 2),
                min_samples_leaf=params.get('rf_min_samples_leaf', 1),
                max_features=params.get('rf_max_features', 'sqrt'),
                random_state=42,
                class_weight='balanced',
            )
        elif model_name == 'SVM':
            kernel = params.get('svm_kernel', 'rbf')
            svm_params = {
                'C': params.get('svm_C', 1.0),
                'kernel': kernel,
                'probability': True,
                'random_state': 42,
                'class_weight': 'balanced',
            }
            if kernel == 'rbf':
                svm_params['gamma'] = params.get('svm_gamma', 'scale')
            elif kernel == 'poly':
                svm_params['degree'] = params.get('svm_degree', 3)
                svm_params['gamma'] = params.get('svm_gamma_poly', 'scale')
            return SVC(**svm_params)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    seed_metrics = []
    seed_per_group = []

    for seed in range(n_seeds):
        model = create_model_from_params(model_name, best_params)
        metrics = evaluate_logo_binary(X, y, groups, model)
        seed_metrics.append(metrics)
        seed_per_group.append(metrics['per_group_auroc'])

    scalar_keys = ['auroc', 'f1', 'precision', 'recall']
    avg = {k: np.nanmean([m[k] for m in seed_metrics]) for k in scalar_keys}
    std = {k: np.nanstd([m[k] for m in seed_metrics]) for k in scalar_keys}

    all_group_ids = sorted(set().union(*[pg.keys() for pg in seed_per_group]))
    avg_per_group = {}
    for gid in all_group_ids:
        vals = [pg[gid] for pg in seed_per_group if gid in pg]
        avg_per_group[gid] = np.nanmean(vals)

    return {
        'auroc_mean': avg['auroc'],
        'auroc_std': std['auroc'],
        'f1_mean': avg['f1'],
        'f1_std': std['f1'],
        'precision_mean': avg['precision'],
        'precision_std': std['precision'],
        'recall_mean': avg['recall'],
        'recall_std': std['recall'],
        'per_group_auroc': avg_per_group,
    }


def run_experiments(df: pd.DataFrame,
                    bert_model: str = 'all-mpnet-base-v2',
                    target_states: Optional[List[str]] = None,
                    n_trials: int = 50,
                    n_jobs: int = 32,
                    n_seeds_search: int = 3,
                    n_seeds_final: int = 5,
                    timeout_per_config: Optional[int] = None,
                    fmodel: str = 'openface3') -> pd.DataFrame:
    """
    Run binary one-vs-rest experiments with Optuna hyperparameter optimization.

    For each state × modality_combo × model:
      1. Sample balanced binary dataset (pos = state, neg = other)
      2. Run Optuna search with LOGO CV as inner evaluation
      3. Final evaluation with best params
      4. Record metrics and best hyperparameters
    """
    print("=" * 70)
    print("Multimodal Binary Classification with Optuna Hyperparameter Search")
    print(f"Face model: {fmodel}")
    print("=" * 70)

    MIN_SAMPLES = 10
    all_states = df['labels'].value_counts()
    if target_states is None:
        target_states = [s for s in all_states.index if all_states[s] >= MIN_SAMPLES]
        skipped = [s for s in all_states.index if all_states[s] < MIN_SAMPLES]
        if skipped:
            print(f"\nSkipping states with <{MIN_SAMPLES} samples: {skipped}")

    print(f"\nTarget states: {target_states}")
    print(f"Optuna trials per config: {n_trials}")
    print(f"Parallel jobs: {n_jobs}")
    print(f"Seeds during search: {n_seeds_search}")
    print(f"Seeds for final eval: {n_seeds_final}")

    for state in target_states:
        print(f"  {state}: {all_states[state]} positive samples")
    print(f"Unlabeled pool: {df['labels'].isna().sum()} samples")

    print("\nPrecomputing features...")
    base_features = precompute_features(df, bert_model, fmodel)

    modality_combos = get_modality_combinations()
    print(f"\nModality ablation ({len(modality_combos)} configs):")
    for combo in modality_combos:
        combo_name = combo_to_name(combo)
        dims = sum(base_features[m].shape[1] for m in combo)
        print(f"  {combo_name}: {dims} features")

    model_names = list(MODEL_SUGGESTORS.keys())
    results = []

    total_configs = len(target_states) * len(modality_combos) * len(model_names)
    config_num = 0

    for state in target_states:
        print(f"\n{'─' * 60}")
        print(f"State: {state} (n={all_states[state]})")
        print(f"{'─' * 60}")

        rng = np.random.default_rng(42)
        indices, y, groups = build_binary_dataset(df, state, rng)

        for combo in modality_combos:
            combo_name = combo_to_name(combo)

            X = np.hstack([base_features[m][indices] for m in combo])

            for model_name in model_names:
                config_num += 1
                print(f"\n[{config_num}/{total_configs}] "
                      f"{state} | {combo_name} | {model_name}")
                print(f"  Running Optuna search ({n_trials} trials, {n_jobs} parallel)...")

                study_name = f"{state}_{combo_name}_{model_name}"
                best_params, best_auroc = run_optuna_search(
                    X, y, groups, model_name,
                    n_trials=n_trials,
                    n_jobs=n_jobs,
                    n_seeds=n_seeds_search,
                    timeout=timeout_per_config,
                    study_name=study_name,
                )

                print(f"  Best search AUROC: {best_auroc:.3f}")
                print(f"  Best params: {best_params}")

                print(f"  Running final evaluation ({n_seeds_final} seeds)...")
                final_metrics = final_evaluation(
                    X, y, groups, model_name, best_params,
                    n_seeds=n_seeds_final
                )

                result_row = {
                    'state': state,
                    'n_positive': all_states[state],
                    'modality': combo_name,
                    'n_modalities': len(combo),
                    'model': model_name,
                    'face_model': fmodel,
                    'search_auroc': best_auroc,
                    'auroc_mean': final_metrics['auroc_mean'],
                    'auroc_std': final_metrics['auroc_std'],
                    'f1_mean': final_metrics['f1_mean'],
                    'f1_std': final_metrics['f1_std'],
                    'precision_mean': final_metrics['precision_mean'],
                    'precision_std': final_metrics['precision_std'],
                    'recall_mean': final_metrics['recall_mean'],
                    'recall_std': final_metrics['recall_std'],
                    'best_params': json.dumps(best_params),
                }

                for gid, auroc in final_metrics['per_group_auroc'].items():
                    result_row[f'auroc_group_{gid}'] = auroc

                results.append(result_row)

                group_str = "  ".join(
                    f"G{gid}={auroc:.2f}"
                    if not np.isnan(auroc) else f"G{gid}=n/a"
                    for gid, auroc in final_metrics['per_group_auroc'].items()
                )
                print(f"  Final AUROC: {final_metrics['auroc_mean']:.3f}"
                      f"±{final_metrics['auroc_std']:.3f}  "
                      f"F1: {final_metrics['f1_mean']:.3f}"
                      f"±{final_metrics['f1_std']:.3f}")
                print(f"  Per-group: {group_str}")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multimodal binary classification with Optuna hyperparameter optimization"
    )
    parser.add_argument("input_file", help="Path to merged CSV with face features")
    parser.add_argument(
        "--states", nargs='+', default=None,
        help="Target states to classify (default: all states in data)"
    )
    parser.add_argument(
        "--n-trials", type=int, default=50,
        help="Number of Optuna trials per configuration (default: 50)"
    )
    parser.add_argument(
        "--n-jobs", type=int, default=32,
        help="Number of parallel Optuna jobs (default: 32)"
    )
    parser.add_argument(
        "--n-seeds-search", type=int, default=3,
        help="Number of seeds during hyperparameter search (default: 3)"
    )
    parser.add_argument(
        "--n-seeds-final", type=int, default=5,
        help="Number of seeds for final evaluation (default: 5)"
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Timeout in seconds per configuration (default: no timeout)"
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

    print(f"Loading: {args.input_file}")
    df = pd.read_csv(args.input_file, low_memory=False)
    print(f"Loaded {len(df)} samples "
          f"({df['labels'].notna().sum()} labeled, "
          f"{df['labels'].isna().sum()} unlabeled)")

    print(f"Face model: {face_model}")

    if face_model == 'hsemotion':
        face_cols = [c for c in df.columns if c.startswith('hsemotion_emb_')]
        if len(face_cols) == 0:
            raise ValueError(
                "No hsemotion_emb_* columns found! "
                "Pass a CSV with HSEmotion features (e.g. *_hsemotion.csv)."
            )
        print(f"Found {len(face_cols)} HSEmotion feature columns")
    else:
        face_cols = [c for c in df.columns if c.startswith('openface')]
        if len(face_cols) == 0:
            raise ValueError(
                "No openface_* columns found! "
                "Pass a CSV with OpenFace features."
            )
        print(f"Found {len(face_cols)} OpenFace feature columns")

    results_df = run_experiments(
        df,
        bert_model=args.embedding_model,
        target_states=args.states,
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        n_seeds_search=args.n_seeds_search,
        n_seeds_final=args.n_seeds_final,
        timeout_per_config=args.timeout,
        fmodel=face_model,
    )

    if args.output is None:
        p = Path(args.input_file)

        window_size = "unknown"
        for part in p.stem.split('_'):
            if part.endswith('s') and part[:-1].isdigit():
                window_size = part
                break

        results_dir = p.parent.parent / "results_multimodal"
        results_dir.mkdir(exist_ok=True)

        output_path = results_dir / f"tps_binary_{window_size}_{face_model}_results.csv"
    else:
        output_path = Path(args.output)

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    print("\n" + "=" * 70)
    print("SUMMARY (AUROC mean after hyperparameter optimization)")
    print("=" * 70)

    pivot = results_df.pivot_table(
        index=['state', 'modality'],
        columns='model',
        values='auroc_mean',
        aggfunc='first'
    )
    print(pivot.to_string(float_format='{:.3f}'.format))

    print("\n" + "=" * 70)
    print("BEST CONFIGURATION PER STATE (highest AUROC)")
    print("=" * 70)
    idx_best = results_df.groupby('state')['auroc_mean'].idxmax()
    best_rows = results_df.loc[idx_best,
                               ['state', 'modality', 'model', 'auroc_mean',
                                'f1_mean', 'best_params']]
    for _, row in best_rows.iterrows():
        print(f"\n{row['state']}:")
        print(f"  Modality: {row['modality']}, Model: {row['model']}")
        print(f"  AUROC: {row['auroc_mean']:.3f}, F1: {row['f1_mean']:.3f}")
        print(f"  Best params: {row['best_params']}")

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
