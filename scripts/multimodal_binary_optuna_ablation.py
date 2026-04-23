"""
Multimodal binary one-vs-rest classification with Optuna hyperparameter optimization.
Extended ablation study separating face embeddings from action units.

For each target state, trains a binary classifier:
  Positive = samples labeled with that state (labels)
  Negative = randomly sampled unlabeled (no-state) windows, balanced 1:1

Features: 
  - Prosodic (eGeMAPS)
  - Transcript (SentenceTransformer embeddings)
  - Face Embeddings (OpenFace unified embeddings)
  - Face AUs (OpenFace action unit features)
  
Ablation: All single, 2-way, 3-way, and 4-way modality combinations

Models:   Logistic Regression, Random Forest, SVM (with hyperparameter tuning)
Eval:     AUROC with Leave-One-Group-Out CV
          Optuna TPE sampler for Bayesian optimization
          Parallel trials for efficient search

Usage:
    python multimodal_binary_optuna_ablation.py data.csv
    python multimodal_binary_optuna_ablation.py data.csv --n-trials 100
    python multimodal_binary_optuna_ablation.py data.csv --n-jobs 64
    python multimodal_binary_optuna_ablation.py data.csv --states Confused Curious Optimistic
"""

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
from sklearn.preprocessing import StandardScaler, normalize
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
            and not col.startswith('openface')]  # Exclude openface cols


def get_openface_embedding_columns(df: pd.DataFrame) -> List[str]:
    """Identify OpenFace unified embedding columns (exclude AUs)."""
    return [col for col in df.columns 
            if col.startswith('openface') and 'unified' in col]


def get_openface_au_columns(df: pd.DataFrame) -> List[str]:
    """Identify OpenFace action unit columns."""
    return [col for col in df.columns 
            if col.startswith('openface') and '_au_' in col]


def get_all_openface_columns(df: pd.DataFrame) -> List[str]:
    """Identify all OpenFace feature columns (embeddings + AUs)."""
    return [col for col in df.columns if col.stoartswith('openface')]


def _extract_features_with_imputation(df: pd.DataFrame, 
                                       cols: List[str]) -> np.ndarray:
    """Extract features and impute NaNs with column means."""
    features = df[cols].values.astype(np.float64)
    
    # Impute NaN with column mean
    col_means = np.nanmean(features, axis=0)
    for i in range(features.shape[1]):
        mask = np.isnan(features[:, i])
        if np.isnan(col_means[i]):
            features[mask, i] = 0.0  # Fallback if entire column is NaN
        else:
            features[mask, i] = col_means[i]
    
    return features


def get_prosodic_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract prosodic features, imputing NaNs with column means."""
    cols = get_prosodic_columns(df)
    features = _extract_features_with_imputation(df, cols)
    print(f"  Prosodic features: {features.shape[1]} columns")
    return features, cols


def get_face_embedding_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract OpenFace unified embedding features only."""
    cols = get_openface_embedding_columns(df)
    features = _extract_features_with_imputation(df, cols)
    print(f"  Face embedding features: {features.shape[1]} columns")
    return features, cols


def get_face_au_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract OpenFace action unit features only."""
    cols = get_openface_au_columns(df)
    features = _extract_features_with_imputation(df, cols)
    print(f"  Face AU features: {features.shape[1]} columns")
    return features, cols


def get_face_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Extract all OpenFace features (embeddings + AUs combined)."""
    cols = get_all_openface_columns(df)
    features = _extract_features_with_imputation(df, cols)
    print(f"  Face features (all): {features.shape[1]} columns")
    return features, cols


def get_sentence_embeddings(texts: List[str],
                            model_name: str = 'all-mpnet-base-v2',
                            batch_size: int = 64) -> np.ndarray:
    """
    Extract sentence embeddings using a SentenceTransformer model.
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
        n_jobs=1,  # Single job since we parallelize at trial level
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
        n_jobs=1,  # Single job since we parallelize at trial level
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
        # Get model with suggested hyperparameters
        model_suggestor = MODEL_SUGGESTORS[model_name]
        
        auroc_scores = []
        for seed in range(n_seeds):
            # Create fresh model instance for each seed
            model = model_suggestor(trial)
            
            # Evaluate with LOGO CV
            metrics = evaluate_logo_binary(X, y, groups, model)
            
            if not np.isnan(metrics['auroc']):
                auroc_scores.append(metrics['auroc'])
        
        if len(auroc_scores) == 0:
            return 0.0  # Worst case if all evaluations failed
        
        return np.mean(auroc_scores)
    
    return objective


# ─────────────────────────────────────────────────────────────
# Feature combination utilities (Extended for face_emb vs face_au)
# ─────────────────────────────────────────────────────────────

def get_modality_combinations(separate_face: bool = True) -> List[Tuple[str, ...]]:
    """
    Split "face" into face_emb and face_au wherever it appeared before.
    
    Previous runs had: prosodic, transcript, face (combined emb+au)
    Now test face_emb and face_au separately in same positions.
    
    Already have: prosodic, transcript, prosodic+transcript
    Need to test: face split into emb vs au in all combos where face appeared
    """
    if separate_face:
        combos = [
            # Split single "face" into its components
            ('face_emb',),
            ('face_au',),
            # Split prosodic+face
            ('prosodic', 'face_emb'),
            ('prosodic', 'face_au'),
            # Split transcript+face
            ('transcript', 'face_emb'),
            ('transcript', 'face_au'),
            # Split prosodic+transcript+face (the full multimodal)
            ('prosodic', 'transcript', 'face_emb'),
            ('prosodic', 'transcript', 'face_au'),
            ('prosodic', 'transcript', 'face_emb', 'face_au'),  # All 4 separate
        ]
    else:
        combos = [
            ('prosodic',),
            ('transcript',),
            ('face',),
            ('prosodic', 'transcript', 'face'),  # All 3
        ]
    
    return combos


def combo_to_name(combo: Tuple[str, ...]) -> str:
    """Convert modality tuple to readable name."""
    if len(combo) == 1:
        return combo[0]
    elif set(combo) == {'prosodic', 'transcript', 'face_emb', 'face_au'}:
        return 'all_4way'
    elif set(combo) == {'prosodic', 'transcript', 'face'}:
        return 'all_3way'
    else:
        return '+'.join(sorted(combo))


# ─────────────────────────────────────────────────────────────
# Main experiment loop with Optuna
# ─────────────────────────────────────────────────────────────

def precompute_features(df: pd.DataFrame,
                        bert_model: str,
                        separate_face: bool = True) -> Dict[str, np.ndarray]:
    """
    Precompute all feature matrices once over the full dataframe.
    Returns dict mapping modality_name -> (n_samples, n_features) array.
    
    If separate_face=True, returns separate 'face_emb' and 'face_au' keys.
    If separate_face=False, returns combined 'face' key.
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
    if separate_face:
        # Separate embeddings and action units
        face_emb, _ = get_face_embedding_features(df)
        face_au, _ = get_face_au_features(df)
        features['face_emb'] = face_emb
        features['face_au'] = face_au
    else:
        # Combined (original behavior)
        face_feats, _ = get_face_features(df)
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
    # Create study with TPE sampler (Bayesian optimization)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        study_name=study_name,
    )
    
    # Create objective function
    objective = create_objective(X, y, groups, model_name, n_seeds=n_seeds)
    
    # Run optimization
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
    # Reconstruct model with best params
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
    
    # Average across seeds
    scalar_keys = ['auroc', 'f1', 'precision', 'recall']
    avg = {k: np.nanmean([m[k] for m in seed_metrics]) for k in scalar_keys}
    std = {k: np.nanstd([m[k] for m in seed_metrics]) for k in scalar_keys}
    
    # Average per-group AUROC across seeds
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
                    separate_face: bool = True,
                    l2_normalize_modalities: bool = False) -> pd.DataFrame:
    """
    Run binary one-vs-rest experiments with Optuna hyperparameter optimization.
    Extended ablation separating face embeddings from action units.

    For each state × modality_combo × model:
      1. Sample balanced binary dataset (pos = state, neg = other)
      2. Run Optuna search with LOGO CV as inner evaluation
      3. Final evaluation with best params
      4. Record metrics and best hyperparameters
    
    Args:
        l2_normalize_modalities: If True, L2-normalize each modality's feature
            vector before concatenation. This ensures each modality contributes
            equally regardless of dimensionality (face=6400 vs prosodic=88).
    """
    print("=" * 70)
    print("Multimodal Binary Classification with Optuna - Extended Ablation")
    print("=" * 70)
    print(f"Face feature separation: {'ENABLED (face_emb + face_au)' if separate_face else 'DISABLED (combined face)'}")
    print(f"L2 modality normalization: {'ENABLED' if l2_normalize_modalities else 'DISABLED'}")

    # Determine target states (filter out states with too few samples)
    MIN_SAMPLES = 10  # Minimum positive samples for meaningful LOGO CV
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

    # Precompute features on the full dataframe
    print("\nPrecomputing features...")
    base_features = precompute_features(df, bert_model, separate_face=separate_face)

    # Get all modality combinations for ablation
    modality_combos = get_modality_combinations(separate_face=separate_face)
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
        
        # Build dataset for this state (use a fixed seed for consistency)
        rng = np.random.default_rng(42)
        indices, y, groups = build_binary_dataset(df, state, rng)

        for combo in modality_combos:
            combo_name = combo_to_name(combo)
            
            # Concatenate features for this combination
            # Optionally L2-normalize each modality before concatenation
            if l2_normalize_modalities:
                modality_arrays = []
                for m in combo:
                    feat = base_features[m][indices]
                    # L2 normalize each sample's modality vector to unit norm
                    feat_normed = normalize(feat, norm='l2', axis=1)
                    modality_arrays.append(feat_normed)
                X = np.hstack(modality_arrays)
            else:
                X = np.hstack([base_features[m][indices] for m in combo])

            for model_name in model_names:
                config_num += 1
                print(f"\n[{config_num}/{total_configs}] "
                      f"{state} | {combo_name} | {model_name}")
                print(f"  Running Optuna search ({n_trials} trials, {n_jobs} parallel)...")
                
                # Run Optuna search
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
                
                # Final evaluation with best params
                print(f"  Running final evaluation ({n_seeds_final} seeds)...")
                final_metrics = final_evaluation(
                    X, y, groups, model_name, best_params,
                    n_seeds=n_seeds_final
                )
                
                # Build result row
                result_row = {
                    'state': state,
                    'n_positive': all_states[state],
                    'modality': combo_name,
                    'n_modalities': len(combo),
                    'modality_list': ','.join(combo),  # Store actual modalities
                    'model': model_name,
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
                
                # Add per-group columns
                for gid, auroc in final_metrics['per_group_auroc'].items():
                    result_row[f'auroc_group_{gid}'] = auroc

                results.append(result_row)

                # Console output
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
        description="Multimodal binary classification with Optuna - Extended ablation (face_emb vs face_au)"
    )
    parser.add_argument("input_file", help="Path to merged CSV with openface features")
    parser.add_argument(
        "--states", nargs='+', default=None,
        help="Target states to classify (default: all states in data)"
    )
    parser.add_argument(
        "--n-trials", type=int, default=25,
        help="Number of Optuna trials per configuration (default: 25)"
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
        "--timeout", type=int, default=480,
        help="Timeout in seconds per Optuna search (default: 480 = 8 min)"
    )
    parser.add_argument(
        "--embedding-model", default='all-mpnet-base-v2',
        help="SentenceTransformer model for transcript embeddings "
             "(default: all-mpnet-base-v2, alt: all-MiniLM-L6-v2)"
    )
    parser.add_argument(
        "--no-separate-face", action="store_true",
        help="Disable face_emb/face_au separation (use combined 'face' like original)"
    )
    parser.add_argument(
        "--l2-normalize", action="store_true",
        help="L2-normalize each modality vector before concatenation (balances dimensionality)"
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
    
    emb_cols = [c for c in openface_cols if 'unified' in c]
    au_cols = [c for c in openface_cols if '_au_' in c]
    print(f"Found {len(openface_cols)} OpenFace columns: {len(emb_cols)} embeddings, {len(au_cols)} AUs")

    separate_face = not args.no_separate_face

    # Run
    results_df = run_experiments(
        df,
        bert_model=args.embedding_model,
        target_states=args.states,
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        n_seeds_search=args.n_seeds_search,
        n_seeds_final=args.n_seeds_final,
        timeout_per_config=args.timeout,
        separate_face=separate_face,
        l2_normalize_modalities=args.l2_normalize,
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
        suffix = "ablation" if separate_face else "combined"
        if args.l2_normalize:
            suffix += "_l2norm"
        output_path = results_dir / f"multimodal_optuna_{window_size}_{suffix}_results.csv"
    else:
        output_path = Path(args.output)

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY (AUROC mean after hyperparameter optimization)")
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

    # Comparison: face_emb vs face_au vs face_emb+face_au (if separate_face enabled)
    if separate_face:
        print("\n" + "=" * 70)
        print("FACE MODALITY COMPARISON (face_emb vs face_au vs combined)")
        print("=" * 70)
        face_comparison = results_df[
            results_df['modality'].isin(['face_emb', 'face_au', 'face_au+face_emb'])
        ].pivot_table(
            index=['state'],
            columns=['modality', 'model'],
            values='auroc_mean',
            aggfunc='first'
        )
        if not face_comparison.empty:
            print(face_comparison.to_string(float_format='{:.3f}'.format))


if __name__ == "__main__":
    main()
