"""
Multimodal binary one-vs-rest classification with Optuna hyperparameter optimization.
SPEED-OPTIMIZED VERSION with GPU XGBoost.

Face model is controlled by the face_model variable at the top of this file.
  - 'openface3'  : uses openface_* columns (pass non-hsemotion CSV)
  - 'hsemotion'  : uses hsemotion_emb_* columns (pass _hsemotion CSV)
                   separate_face is forced to False for hsemotion (no AU columns)

Changes vs. the base nested-CV script:
  - RandomForest replaced by XGBoost (GPU accelerated when available)
  - SVM uses linear kernel only (RBF is O(n^2 * d) — untenable at d=6400)
  - Narrower hyperparameter ranges on tree-based models
  - n-trials default reduced to 15 (trial-budget experiments converge fast)

Nested Leave-One-Group-Out protocol:
  - Outer LOGO: produces reported AUROC (held-out group never seen during tuning)
  - Inner LOGO: used by Optuna to select hyperparameters within each outer fold
  - Best hyperparameters are selected INDEPENDENTLY per outer fold

Usage:
    python hsemotion_tps_optuna.py data.csv
    python hsemotion_tps_optuna.py data.csv --n-trials 20
    python hsemotion_tps_optuna.py data.csv --states Optimistic
"""

# ─────────────────────────────────────────────────────────────
# Face model selection: 'openface3' or 'hsemotion'
# ─────────────────────────────────────────────────────────────
face_model = 'hsemotion'

import pandas as pd
import numpy as np
import argparse
import warnings
import json
import subprocess
import optuna
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sentence_transformers import SentenceTransformer

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─────────────────────────────────────────────────────────────
# GPU / XGBoost detection
# ─────────────────────────────────────────────────────────────

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("WARNING: xgboost not installed; falling back to RandomForest. "
          "Install: pip install xgboost")
    from sklearn.ensemble import RandomForestClassifier

HAS_GPU = False
try:
    r = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    if r.returncode == 0:
        HAS_GPU = True
        print("GPU detected — XGBoost will use gpu_hist")
except FileNotFoundError:
    print("No GPU detected — XGBoost will use CPU 'hist'")


# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────

PROSODIC_KEYWORDS = [
    'F0', 'loudness', 'spectral', 'mfcc', 'jitter', 'shimmer',
    'HNR', 'logRel', 'frequency', 'bandwidth', 'amplitude',
    'alpha', 'hammarberg', 'slope', 'Voiced', 'Unvoiced',
    'equivalentSoundLevel', 'Peaks'
]


def get_prosodic_columns(df):
    return [c for c in df.columns
            if any(kw in c for kw in PROSODIC_KEYWORDS)
            and not c.startswith('openface')
            and not c.startswith('hsemotion_emb_')]


def get_openface_embedding_columns(df):
    return [c for c in df.columns
            if c.startswith('openface') and 'unified' in c]


def get_openface_au_columns(df):
    return [c for c in df.columns
            if c.startswith('openface') and '_au_' in c]


def get_all_openface_columns(df):
    return [c for c in df.columns if c.startswith('openface')]


def get_hsemotion_columns(df):
    return [c for c in df.columns if c.startswith('hsemotion_emb_')]


def _extract_with_imputation(df, cols):
    """Extract features with vectorized NaN imputation using column means."""
    features = df[cols].values.astype(np.float64)
    col_means = np.nanmean(features, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_mask = np.isnan(features)
    if nan_mask.any():
        features = np.where(nan_mask, col_means[np.newaxis, :], features)
    return features


def get_prosodic_features(df):
    cols = get_prosodic_columns(df)
    feats = _extract_with_imputation(df, cols)
    print(f"  Prosodic features: {feats.shape[1]} columns")
    return feats, cols


def get_face_embedding_features(df):
    """OpenFace unified embeddings only (used when separate_face=True)."""
    cols = get_openface_embedding_columns(df)
    feats = _extract_with_imputation(df, cols)
    print(f"  Face embedding features: {feats.shape[1]} columns")
    return feats, cols


def get_face_au_features(df):
    """OpenFace action unit features only (used when separate_face=True)."""
    cols = get_openface_au_columns(df)
    feats = _extract_with_imputation(df, cols)
    print(f"  Face AU features: {feats.shape[1]} columns")
    return feats, cols


def get_face_features(df, fmodel):
    """All face features for the given model (used when separate_face=False)."""
    if fmodel == 'hsemotion':
        cols = get_hsemotion_columns(df)
    else:
        cols = get_all_openface_columns(df)
    feats = _extract_with_imputation(df, cols)
    print(f"  Face features ({fmodel}): {feats.shape[1]} columns")
    return feats, cols


def get_sentence_embeddings(texts, model_name='all-mpnet-base-v2', batch_size=128):
    print(f"  Loading SentenceTransformer: {model_name}")
    model = SentenceTransformer(model_name)
    clean = [str(t) if pd.notna(t) else "" for t in texts]
    device = 'cuda' if HAS_GPU else 'cpu'
    print(f"  Encoding {len(clean)} texts on {device}...")
    emb = model.encode(clean, batch_size=batch_size, show_progress_bar=True,
                       convert_to_numpy=True, device=device)
    print(f"  Transcript embeddings: {emb.shape}")
    return emb


# ─────────────────────────────────────────────────────────────
# Data preparation
# ─────────────────────────────────────────────────────────────

def build_binary_dataset(df, target_state, rng):
    pos_mask = df['labels'] == target_state
    neg_pool_mask = ~pos_mask
    pos_idx = df.index[pos_mask].values
    neg_pool_idx = df.index[neg_pool_mask].values
    n_pos = len(pos_idx)
    neg_idx = rng.choice(neg_pool_idx,
                         size=min(n_pos, len(neg_pool_idx)),
                         replace=False)
    indices = np.concatenate([pos_idx, neg_idx])
    labels = np.concatenate([np.ones(len(pos_idx)), np.zeros(len(neg_idx))])
    groups = df.loc[indices, 'groupID'].values
    return indices, labels, groups


# ─────────────────────────────────────────────────────────────
# Hyperparameter search spaces — speed optimized
# ─────────────────────────────────────────────────────────────

def suggest_logistic_regression(trial):
    C = trial.suggest_float('lr_C', 1e-3, 10.0, log=True)
    penalty = trial.suggest_categorical('lr_penalty', ['l1', 'l2'])
    solver = 'saga' if penalty == 'l1' else 'lbfgs'
    return LogisticRegression(
        C=C, penalty=penalty, solver=solver,
        max_iter=2000, random_state=42,
        class_weight='balanced', n_jobs=1,
    )


def suggest_xgboost(trial):
    """GPU-accelerated XGBoost. Replaces RandomForest."""
    params = {
        'n_estimators': trial.suggest_int('xgb_n_est', 100, 300, step=50),
        'max_depth': trial.suggest_int('xgb_depth', 3, 6),
        'learning_rate': trial.suggest_float('xgb_lr', 0.05, 0.3, log=True),
        'subsample': trial.suggest_float('xgb_sub', 0.7, 1.0),
        'colsample_bytree': trial.suggest_float('xgb_cs', 0.5, 1.0),
        'min_child_weight': trial.suggest_int('xgb_mcw', 1, 5),
        'reg_lambda': trial.suggest_float('xgb_lambda', 1e-2, 10, log=True),
        'random_state': 42,
        'eval_metric': 'logloss',
        'verbosity': 0,
        'n_jobs': -1,
    }
    if HAS_XGB:
        if HAS_GPU:
            params['tree_method'] = 'hist'
            params['device'] = 'cuda'
        else:
            params['tree_method'] = 'hist'
        return xgb.XGBClassifier(**params)
    else:
        return RandomForestClassifier(
            n_estimators=params['n_estimators'],
            max_depth=params['max_depth'],
            random_state=42, class_weight='balanced', n_jobs=-1,
        )


def suggest_linear_svm(trial):
    """LinearSVC with calibration. RBF-SVM is too slow at d=6400."""
    C = trial.suggest_float('svm_C', 1e-3, 10.0, log=True)
    base = LinearSVC(
        C=C, max_iter=3000, random_state=42,
        class_weight='balanced', dual='auto',
    )
    return CalibratedClassifierCV(base, cv=3, method='sigmoid', n_jobs=1)


MODEL_SUGGESTORS = {
    'LogisticRegression': suggest_logistic_regression,
    'XGBoost': suggest_xgboost,
    # 'LinearSVM': suggest_linear_svm,  # disabled for speed; re-enable via --skip-models
}


def create_model_from_params(model_name, params):
    if model_name == 'LogisticRegression':
        penalty = params.get('lr_penalty', 'l2')
        solver = 'saga' if penalty == 'l1' else 'lbfgs'
        return LogisticRegression(
            C=params.get('lr_C', 1.0),
            penalty=penalty, solver=solver,
            max_iter=2000, random_state=42,
            class_weight='balanced',
        )
    elif model_name == 'XGBoost':
        xgb_params = {
            'n_estimators': params.get('xgb_n_est', 200),
            'max_depth': params.get('xgb_depth', 6),
            'learning_rate': params.get('xgb_lr', 0.1),
            'subsample': params.get('xgb_sub', 0.8),
            'colsample_bytree': params.get('xgb_cs', 0.8),
            'min_child_weight': params.get('xgb_mcw', 1),
            'reg_lambda': params.get('xgb_lambda', 1.0),
            'random_state': 42,
            'eval_metric': 'logloss',
            'verbosity': 0,
            'n_jobs': -1,
        }
        if HAS_XGB:
            if HAS_GPU:
                xgb_params['tree_method'] = 'hist'
                xgb_params['device'] = 'cuda'
            else:
                xgb_params['tree_method'] = 'hist'
            return xgb.XGBClassifier(**xgb_params)
        else:
            return RandomForestClassifier(
                n_estimators=xgb_params['n_estimators'],
                max_depth=xgb_params['max_depth'],
                random_state=42, class_weight='balanced',
            )
    elif model_name == 'LinearSVM':
        base = LinearSVC(
            C=params.get('svm_C', 1.0),
            max_iter=3000, random_state=42,
            class_weight='balanced', dual='auto',
        )
        return CalibratedClassifierCV(base, cv=3, method='sigmoid', n_jobs=1)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─────────────────────────────────────────────────────────────
# Inner LOGO CV
# ─────────────────────────────────────────────────────────────

def inner_logo_auroc(X_tr, y_tr, g_tr, model):
    inner_logo = LeaveOneGroupOut()
    all_true, all_prob = [], []
    for tr_idx, va_idx in inner_logo.split(X_tr, y_tr, g_tr):
        X_a, X_b = X_tr[tr_idx], X_tr[va_idx]
        y_a, y_b = y_tr[tr_idx], y_tr[va_idx]
        if len(np.unique(y_a)) < 2 or len(np.unique(y_b)) < 2:
            continue
        scaler = StandardScaler()
        X_a = scaler.fit_transform(X_a)
        X_b = scaler.transform(X_b)
        model.fit(X_a, y_a)
        prob = model.predict_proba(X_b)[:, 1]
        all_true.append(y_b)
        all_prob.append(prob)
    if not all_true:
        return np.nan
    y_true_all = np.concatenate(all_true)
    y_prob_all = np.concatenate(all_prob)
    if len(np.unique(y_true_all)) < 2:
        return np.nan
    return roc_auc_score(y_true_all, y_prob_all)


def create_inner_objective(X_tr, y_tr, g_tr, model_name):
    def objective(trial):
        model = MODEL_SUGGESTORS[model_name](trial)
        auroc = inner_logo_auroc(X_tr, y_tr, g_tr, model)
        return 0.0 if np.isnan(auroc) else auroc
    return objective


# ─────────────────────────────────────────────────────────────
# Nested LOGO evaluation
# ─────────────────────────────────────────────────────────────

def nested_logo_evaluation(X, y, groups, model_name, n_trials, n_jobs,
                           timeout=None, study_name_prefix="study",
                           verbose=True, pca_n_components=None):
    """
    Outer LOGO with optional PCA fit per outer training fold.
    PCA is fit on the outer training fold and applied to both outer train
    and test data, and used by the inner LOGO via a pre-transformed matrix.
    This keeps the test group strictly out of the PCA basis.
    """
    outer_logo = LeaveOneGroupOut()
    all_true, all_prob, all_pred = [], [], []
    per_group_auroc = {}
    fold_best_params = []
    fold_best_search_auroc = []

    import time as _time

    for fold_i, (tr_idx, te_idx) in enumerate(outer_logo.split(X, y, groups)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr, g_te = groups[tr_idx], groups[te_idx]
        held_out = int(g_te[0])

        if (len(np.unique(g_tr)) < 2
                or len(np.unique(y_tr)) < 2
                or len(np.unique(y_te)) < 2):
            per_group_auroc[held_out] = np.nan
            fold_best_params.append(None)
            fold_best_search_auroc.append(np.nan)
            continue

        t_fold = _time.time()

        if pca_n_components is not None and X_tr.shape[1] > pca_n_components:
            n_comp = min(pca_n_components, X_tr.shape[1], X_tr.shape[0] - 1)
            pca = PCA(n_components=n_comp, random_state=42)
            X_tr = pca.fit_transform(X_tr)
            X_te = pca.transform(X_te)

        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=42),
            study_name=f"{study_name_prefix}_fold{fold_i}",
        )
        objective = create_inner_objective(X_tr, y_tr, g_tr, model_name)
        study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs,
                       timeout=timeout, show_progress_bar=False)

        best_params = study.best_params
        fold_best_params.append(best_params)
        fold_best_search_auroc.append(study.best_value)

        model = create_model_from_params(model_name, best_params)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        model.fit(X_tr_s, y_tr)
        y_prob = model.predict_proba(X_te_s)[:, 1]
        y_pred = model.predict(X_te_s)

        all_true.append(y_te)
        all_prob.append(y_prob)
        all_pred.append(y_pred)
        per_group_auroc[held_out] = roc_auc_score(y_te, y_prob)

        if verbose:
            fold_dt = _time.time() - t_fold
            pca_str = f"pca={X_tr.shape[1]}" if pca_n_components else ""
            print(f"    fold {fold_i+1}/9 (G{held_out}): "
                  f"AUROC={per_group_auroc[held_out]:.3f}  "
                  f"inner_best={study.best_value:.3f}  "
                  f"[{fold_dt:.0f}s] {pca_str}",
                  flush=True)

    if not all_true:
        return {
            'auroc': np.nan, 'f1': np.nan,
            'precision': np.nan, 'recall': np.nan,
            'per_group_auroc': per_group_auroc,
            'fold_best_params': fold_best_params,
            'fold_best_search_auroc': fold_best_search_auroc,
        }

    y_true = np.concatenate(all_true)
    y_prob = np.concatenate(all_prob)
    y_pred = np.concatenate(all_pred)
    auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan

    return {
        'auroc': auroc,
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'per_group_auroc': per_group_auroc,
        'fold_best_params': fold_best_params,
        'fold_best_search_auroc': fold_best_search_auroc,
    }


def nested_logo_with_reseeding(X_full, indices_by_seed, y_by_seed, groups_by_seed,
                               model_name, n_trials, n_jobs,
                               timeout=None, study_name_prefix="study",
                               pca_n_components=None):
    seed_results = []
    for seed_i, (idxs, y_s, g_s) in enumerate(
            zip(indices_by_seed, y_by_seed, groups_by_seed)):
        X_s = X_full[idxs]
        res = nested_logo_evaluation(
            X_s, y_s, g_s, model_name,
            n_trials=n_trials, n_jobs=n_jobs, timeout=timeout,
            study_name_prefix=f"{study_name_prefix}_seed{seed_i}",
            pca_n_components=pca_n_components,
        )
        seed_results.append(res)

    scalar_keys = ['auroc', 'f1', 'precision', 'recall']
    avg = {k: np.nanmean([r[k] for r in seed_results]) for k in scalar_keys}
    std = {k: np.nanstd([r[k] for r in seed_results]) for k in scalar_keys}

    all_gids = sorted(set().union(*[r['per_group_auroc'].keys()
                                    for r in seed_results]))
    per_group_mean = {}
    for gid in all_gids:
        vals = [r['per_group_auroc'][gid] for r in seed_results
                if gid in r['per_group_auroc']]
        per_group_mean[gid] = np.nanmean(vals)

    all_params = []
    for r in seed_results:
        for p in r['fold_best_params']:
            if p is not None:
                all_params.append(json.dumps(p, sort_keys=True))
    param_freq = Counter(all_params).most_common()

    return {
        'auroc_mean': avg['auroc'],
        'auroc_std': std['auroc'],
        'f1_mean': avg['f1'],
        'f1_std': std['f1'],
        'precision_mean': avg['precision'],
        'precision_std': std['precision'],
        'recall_mean': avg['recall'],
        'recall_std': std['recall'],
        'per_group_auroc': per_group_mean,
        'param_frequency': param_freq,
        'seed_results': seed_results,
    }


# ─────────────────────────────────────────────────────────────
# Modality combinations
# ─────────────────────────────────────────────────────────────

def get_modality_combinations(separate_face=True):
    """
    When separate_face=True (openface3 only):
      8-config ablation splitting face into face_emb and face_au.
    When separate_face=False (openface3 combined or hsemotion):
      6-config ablation treating face as a single modality.
    """
    if separate_face:
        return [
            ('prosodic',),
            ('transcript',),
            ('face_emb',),
            ('face_au',),
            ('prosodic', 'transcript'),
            ('transcript', 'face_emb'),
            ('transcript', 'face_au'),
            ('prosodic', 'transcript', 'face_emb', 'face_au'),
        ]
    else:
        return [
            ('prosodic',), ('transcript',), ('face',),
            ('prosodic', 'transcript'),
            ('transcript', 'face'),
            ('prosodic', 'transcript', 'face'),
        ]


def combo_to_name(combo):
    if len(combo) == 1:
        return combo[0]
    if set(combo) == {'prosodic', 'transcript', 'face_emb', 'face_au'}:
        return 'all_4way'
    if set(combo) == {'prosodic', 'transcript', 'face'}:
        return 'all_3way'
    return '+'.join(sorted(combo))


# ─────────────────────────────────────────────────────────────
# Experiment runner
# ─────────────────────────────────────────────────────────────

def precompute_features(df, bert_model, separate_face=True, fmodel='openface3'):
    features = {}
    feats, _ = get_prosodic_features(df)
    features['prosodic'] = feats
    emb = get_sentence_embeddings(df['transcript'].tolist(), model_name=bert_model)
    features['transcript'] = emb
    if fmodel == 'hsemotion':
        # hsemotion has no AU split — always treated as a single face modality
        ff, _ = get_face_features(df, fmodel='hsemotion')
        features['face'] = ff
    elif separate_face:
        fe, _ = get_face_embedding_features(df)
        fa, _ = get_face_au_features(df)
        features['face_emb'] = fe
        features['face_au'] = fa
    else:
        ff, _ = get_face_features(df, fmodel='openface3')
        features['face'] = ff
    return features


def run_experiments(df, bert_model='all-mpnet-base-v2', target_states=None,
                    n_trials=15, n_jobs=1, n_neg_seeds=3,
                    timeout_per_search=None, separate_face=True,
                    l2_normalize_modalities=False,
                    skip_models=None,
                    pca_face_emb_components=None,
                    fmodel='openface3'):
    print("=" * 70)
    print("Multimodal Binary Classification — NESTED LOGO CV (SPEED-OPT)")
    print(f"Face model: {fmodel}")
    print("=" * 70)
    print(f"Models: {list(MODEL_SUGGESTORS.keys())}")
    if skip_models:
        print(f"Skipping: {skip_models}")
    print(f"GPU XGBoost: {HAS_XGB and HAS_GPU}")
    print(f"Face separation: {separate_face}")
    print(f"L2 modality normalization: {l2_normalize_modalities}")

    MIN_SAMPLES = 10
    all_states = df['labels'].value_counts()
    if target_states is None:
        target_states = [s for s in all_states.index if all_states[s] >= MIN_SAMPLES]
        skipped = [s for s in all_states.index if all_states[s] < MIN_SAMPLES]
        if skipped:
            print(f"\nSkipping states with <{MIN_SAMPLES} samples: {skipped}")

    print(f"\nTarget states: {target_states}")
    print(f"Optuna trials per outer fold: {n_trials}")
    print(f"Parallel jobs: {n_jobs}")
    print(f"Negative-resampling seeds: {n_neg_seeds}")
    for state in target_states:
        print(f"  {state}: {all_states[state]} positive samples")

    print("\nPrecomputing features...")
    base_features = precompute_features(df, bert_model,
                                        separate_face=separate_face,
                                        fmodel=fmodel)

    modality_combos = get_modality_combinations(separate_face=separate_face)
    print(f"\nModality ablation ({len(modality_combos)} configs):")
    for combo in modality_combos:
        dims = sum(base_features[m].shape[1] for m in combo)
        print(f"  {combo_to_name(combo)}: {dims} features")

    active_models = [m for m in MODEL_SUGGESTORS.keys()
                     if not skip_models or m not in skip_models]

    results = []
    total_configs = len(target_states) * len(modality_combos) * len(active_models)
    config_num = 0

    for state in target_states:
        print(f"\n{'─' * 60}")
        print(f"State: {state} (n={all_states[state]})")
        print(f"{'─' * 60}")

        indices_by_seed, y_by_seed, groups_by_seed = [], [], []
        for seed in range(n_neg_seeds):
            rng = np.random.default_rng(seed)
            idxs, y_s, g_s = build_binary_dataset(df, state, rng)
            indices_by_seed.append(idxs)
            y_by_seed.append(y_s)
            groups_by_seed.append(g_s)

        for combo in modality_combos:
            combo_name = combo_to_name(combo)
            if l2_normalize_modalities:
                parts = [normalize(base_features[m], norm='l2', axis=1)
                         for m in combo]
                X_full = np.hstack(parts)
            else:
                X_full = np.hstack([base_features[m] for m in combo])

            for model_name in active_models:
                config_num += 1
                # PCA applies to any combo containing high-dimensional face features
                # (face_emb in openface3 separate mode, face in combined/hsemotion mode)
                use_pca = (pca_face_emb_components is not None
                           and ('face_emb' in combo or 'face' in combo))
                pca_label = (f" [PCA→{pca_face_emb_components}d]"
                             if use_pca else "")
                print(f"\n[{config_num}/{total_configs}] "
                      f"{state} | {combo_name} ({X_full.shape[1]}d) | "
                      f"{model_name}{pca_label}")

                metrics = nested_logo_with_reseeding(
                    X_full,
                    indices_by_seed=indices_by_seed,
                    y_by_seed=y_by_seed,
                    groups_by_seed=groups_by_seed,
                    model_name=model_name,
                    n_trials=n_trials,
                    n_jobs=n_jobs,
                    timeout=timeout_per_search,
                    study_name_prefix=f"{state}_{combo_name}_{model_name}",
                    pca_n_components=pca_face_emb_components if use_pca else None,
                )

                row = {
                    'state': state,
                    'n_positive': int(all_states[state]),
                    'modality': combo_name,
                    'n_modalities': len(combo),
                    'modality_list': ','.join(combo),
                    'model': model_name,
                    'face_model': fmodel,
                    'auroc_mean': metrics['auroc_mean'],
                    'auroc_std': metrics['auroc_std'],
                    'f1_mean': metrics['f1_mean'],
                    'f1_std': metrics['f1_std'],
                    'precision_mean': metrics['precision_mean'],
                    'precision_std': metrics['precision_std'],
                    'recall_mean': metrics['recall_mean'],
                    'recall_std': metrics['recall_std'],
                    'param_frequency_top3': json.dumps(metrics['param_frequency'][:3]),
                }
                for gid, a in metrics['per_group_auroc'].items():
                    row[f'auroc_group_{gid}'] = a
                results.append(row)

                gstr = "  ".join(
                    f"G{gid}={a:.2f}" if not np.isnan(a) else f"G{gid}=n/a"
                    for gid, a in metrics['per_group_auroc'].items()
                )
                print(f"  AUROC: {metrics['auroc_mean']:.3f}±{metrics['auroc_std']:.3f}  "
                      f"F1: {metrics['f1_mean']:.3f}")
                print(f"  Per-group: {gstr}")

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Speed-optimized nested LOGO CV with GPU XGBoost"
    )
    parser.add_argument("input_file")
    parser.add_argument("--states", nargs='+', default=None)
    parser.add_argument("--n-trials", type=int, default=15,
                        help="Optuna trials per outer fold (default: 15)")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel Optuna trials (default: 1). "
                             "KEEP AT 1 when using GPU XGBoost — multiple "
                             "concurrent GPU contexts from Python threads "
                             "cause XGBoost to silently fall back to CPU. "
                             "Only raise this if you disabled XGBoost.")
    parser.add_argument("--n-neg-seeds", type=int, default=3,
                        help="Negative-resampling seeds (default: 3)")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--embedding-model", default='all-mpnet-base-v2')
    parser.add_argument("--no-separate-face", action="store_true",
                        help="Treat face as single modality (openface3 only; "
                             "always active for hsemotion which has no AU split)")
    parser.add_argument("--l2-normalize", action="store_true")
    parser.add_argument("--skip-models", nargs='+', default=None,
                        help="Model names to skip, e.g. --skip-models LinearSVM")
    parser.add_argument("--pca-face-emb", type=int, default=128,
                        help="PCA dimensions for face feature configs (default: 128). "
                             "Set to 0 to disable. Applied per outer fold on "
                             "training data only (no leakage).")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    print(f"Loading: {args.input_file}")
    df = pd.read_csv(args.input_file, low_memory=False)
    print(f"Loaded {len(df)} samples "
          f"({df['labels'].notna().sum()} labeled, "
          f"{df['labels'].isna().sum()} unlabeled)")

    print(f"Face model: {face_model}")

    if face_model == 'hsemotion':
        face_cols = [c for c in df.columns if c.startswith('hsemotion_emb_')]
        if not face_cols:
            raise ValueError(
                "No hsemotion_emb_* columns found! "
                "Pass a CSV with HSEmotion features (e.g. *_hsemotion.csv)."
            )
        print(f"Found {len(face_cols)} HSEmotion feature columns")
        separate_face = False  # hsemotion has no AU split
    else:
        openface_cols = [c for c in df.columns if c.startswith('openface')]
        if not openface_cols:
            raise ValueError("No openface_* columns found! "
                             "Pass a CSV with OpenFace features.")
        emb_cols = [c for c in openface_cols if 'unified' in c]
        au_cols = [c for c in openface_cols if '_au_' in c]
        print(f"Found {len(openface_cols)} OpenFace columns: "
              f"{len(emb_cols)} embeddings, {len(au_cols)} AUs")
        separate_face = not args.no_separate_face

    pca_components = args.pca_face_emb if args.pca_face_emb > 0 else None

    results_df = run_experiments(
        df,
        bert_model=args.embedding_model,
        target_states=args.states,
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        n_neg_seeds=args.n_neg_seeds,
        timeout_per_search=args.timeout,
        separate_face=separate_face,
        l2_normalize_modalities=args.l2_normalize,
        skip_models=args.skip_models,
        pca_face_emb_components=pca_components,
        fmodel=face_model,
    )

    if args.output is None:
        p = Path(args.input_file)
        window = "unknown"
        for part in p.stem.split('_'):
            if part.endswith('s') and part[:-1].isdigit():
                window = part
                break
        out_dir = p.parent.parent / "results_multimodal"
        out_dir.mkdir(exist_ok=True)
        suffix = "nested_gpu_ablation" if separate_face else "nested_gpu_combined"
        if args.l2_normalize:
            suffix += "_l2norm"
        output_path = out_dir / f"tps_binary_{window}_{face_model}_{suffix}_results.csv"
    else:
        output_path = Path(args.output)

    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    print("\n" + "=" * 70)
    print("SUMMARY (nested-CV AUROC)")
    print("=" * 70)
    pivot = results_df.pivot_table(
        index=['state', 'modality'], columns='model',
        values='auroc_mean', aggfunc='first'
    )
    print(pivot.to_string(float_format='{:.3f}'.format))

    print("\n" + "=" * 70)
    print("BEST CONFIGURATION PER STATE")
    print("=" * 70)
    idx_best = results_df.groupby('state')['auroc_mean'].idxmax()
    best = results_df.loc[idx_best, ['state', 'modality', 'model',
                                     'auroc_mean', 'auroc_std', 'f1_mean',
                                     'param_frequency_top3']]
    for _, row in best.iterrows():
        print(f"\n{row['state']}:")
        print(f"  {row['modality']} | {row['model']}")
        print(f"  AUROC: {row['auroc_mean']:.3f} ± {row['auroc_std']:.3f}, "
              f"F1: {row['f1_mean']:.3f}")
        print(f"  Most-frequent params: {row['param_frequency_top3']}")


if __name__ == "__main__":
    main()
