"""
Verify best-per-state results from multimodal_binary_optuna_ablation_fast.py.

Reads a results CSV produced by the main script, picks the best (highest
auroc_mean) row per state, and re-runs the nested LOGO CV for just that
(state, modality, model) combination. Because the original script performs
per-outer-fold Optuna search, we do the same here

Usage:
    python verify_best_configs.py data.csv results.csv
    python verify_best_configs.py data.csv results.csv --n-trials 15
    python verify_best_configs.py data.csv results.csv --states Frustrated Curious
"""

import pandas as pd
import numpy as np
import argparse
import warnings
from pathlib import Path

# Import the same functions used in the original script to ensure consistency in dataset building and CV procedure
from multimodal_binary_optuna_ablation_fast import (
    precompute_features,
    build_binary_dataset,
    nested_logo_with_reseeding,
    combo_to_name,
    get_modality_combinations,
    MODEL_SUGGESTORS,
    HAS_XGB,
    HAS_GPU,
)

from sklearn.preprocessing import normalize

warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────────────────────
# Map modality-combo NAME (e.g. "face_emb+transcript") back to tuple
# ─────────────────────────────────────────────────────────────

def resolve_modality_name(name, separate_face=True):
    """Find the combo tuple whose combo_to_name(...) equals `name`."""
    for combo in get_modality_combinations(separate_face=separate_face):
        if combo_to_name(combo) == name:
            return combo
    # Fallback: try the other separate_face setting
    for combo in get_modality_combinations(separate_face=not separate_face):
        if combo_to_name(combo) == name:
            return combo
    raise ValueError(f"Could not resolve modality name: {name!r}")


# ─────────────────────────────────────────────────────────────
# Pick best row per state from results CSV
# ─────────────────────────────────────────────────────────────

def pick_best_per_state(results_df, states=None):
    """For each state, return the row with the highest auroc_mean."""
    if states is not None:
        results_df = results_df[results_df['state'].isin(states)]
    idx = results_df.groupby('state')['auroc_mean'].idxmax()
    return results_df.loc[idx].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# Build X_full for one (state, modality-combo) combination
# ─────────────────────────────────────────────────────────────

def assemble_features(base_features, combo, l2_normalize):
    """Stack modality feature blocks and return (X_full, face_emb_slice)."""
    parts = []
    face_emb_slice = None
    running_col = 0
    for m in combo:
        feat = base_features[m]
        if l2_normalize:
            feat = normalize(feat, norm='l2', axis=1)
        if m == 'face_emb':
            face_emb_slice = (running_col, running_col + feat.shape[1])
        parts.append(feat)
        running_col += feat.shape[1]
    return np.hstack(parts), face_emb_slice


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Re-run nested LOGO CV on best-per-state configs from a results CSV"
    )
    parser.add_argument("input_file", help="Original data CSV")
    parser.add_argument("results_file", help="Results CSV from main script")
    parser.add_argument("--states", nargs='+', default=None,
                        help="Only verify these states (default: all)")
    parser.add_argument("--n-trials", type=int, default=15,
                        help="Optuna trials per outer fold (match your original run!)")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--n-neg-seeds", type=int, default=3,
                        help="Must match the original run for reproducibility")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--embedding-model", default='all-mpnet-base-v2')
    parser.add_argument("--no-separate-face", action="store_true")
    parser.add_argument("--l2-normalize", action="store_true")
    parser.add_argument("--pca-face-emb", type=int, default=128,
                        help="Must match original run (default: 128). 0 to disable.")
    parser.add_argument("-o", "--output", default=None,
                        help="Where to save verification results CSV")
    args = parser.parse_args()

    separate_face = not args.no_separate_face
    pca_components = args.pca_face_emb if args.pca_face_emb > 0 else None

    # ── Load data + results ─────────────────────────────────────
    print(f"Loading data: {args.input_file}")
    df = pd.read_csv(args.input_file, low_memory=False)
    print(f"  {len(df)} rows, {df['labels'].notna().sum()} labeled")

    print(f"Loading results: {args.results_file}")
    results_df = pd.read_csv(args.results_file)
    print(f"  {len(results_df)} rows  |  states: {sorted(results_df['state'].unique())}")

    best_df = pick_best_per_state(results_df, states=args.states)
    print(f"\nVerifying {len(best_df)} best-per-state configuration(s):")
    for _, r in best_df.iterrows():
        print(f"  {r['state']:14s} → {r['modality']:30s} | {r['model']:18s} "
              f"| original AUROC = {r['auroc_mean']:.3f} ± {r['auroc_std']:.3f}")

    # ── Precompute features once (shared across states) ─────────
    print(f"\nPrecomputing features (GPU XGBoost: {HAS_XGB and HAS_GPU})...")
    base_features = precompute_features(df, args.embedding_model,
                                        separate_face=separate_face)

    # ── Re-run nested CV for each best config ───────────────────
    all_states_count = df['labels'].value_counts()
    verification_rows = []

    for i, row in best_df.iterrows():
        state = row['state']
        combo_name = row['modality']
        model_name = row['model']

        print(f"\n{'=' * 70}")
        print(f"[{i+1}/{len(best_df)}] Verifying: {state} | {combo_name} | {model_name}")
        print(f"{'=' * 70}")

        if model_name not in MODEL_SUGGESTORS:
            print(f"  SKIP — model {model_name!r} not in current MODEL_SUGGESTORS "
                  f"(did you disable it in the main script?)")
            continue

        combo = resolve_modality_name(combo_name, separate_face=separate_face)

        # Rebuild the exact dataset the original run used — same seeds.
        indices_by_seed, y_by_seed, groups_by_seed = [], [], []
        for seed in range(args.n_neg_seeds):
            rng = np.random.default_rng(seed)
            idxs, y_s, g_s = build_binary_dataset(df, state, rng)
            indices_by_seed.append(idxs)
            y_by_seed.append(y_s)
            groups_by_seed.append(g_s)

        X_full, face_emb_slice = assemble_features(
            base_features, combo, l2_normalize=args.l2_normalize
        )
        use_pca = (pca_components is not None and 'face_emb' in combo)
        print(f"  Feature dim: {X_full.shape[1]}"
              f"{' | face_emb PCA → ' + str(pca_components) + 'd' if use_pca else ''}")

        metrics = nested_logo_with_reseeding(
            X_full,
            indices_by_seed=indices_by_seed,
            y_by_seed=y_by_seed,
            groups_by_seed=groups_by_seed,
            model_name=model_name,
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            timeout=args.timeout,
            study_name_prefix=f"verify_{state}_{combo_name}_{model_name}",
            pca_n_components=pca_components if use_pca else None,
            face_emb_slice=face_emb_slice if use_pca else None,
        )

        print(f"\n  Original: AUROC = {row['auroc_mean']:.3f} ± {row['auroc_std']:.3f}"
              f"   F1 = {row['f1_mean']:.3f}")
        print(f"  Verified: AUROC = {metrics['auroc_mean']:.3f} ± {metrics['auroc_std']:.3f}"
              f"   F1 = {metrics['f1_mean']:.3f}")
        delta = metrics['auroc_mean'] - row['auroc_mean']
        flag = "nice" if abs(delta) < 0.005 else ("≈" if abs(delta) < 0.02 else "not nice")
        print(f"  change in AUROC = {delta:+.4f}  {flag}")

        verification_rows.append({
            'state': state,
            'modality': combo_name,
            'model': model_name,
            'original_auroc_mean': row['auroc_mean'],
            'original_auroc_std': row['auroc_std'],
            'original_f1_mean': row['f1_mean'],
            'verified_auroc_mean': metrics['auroc_mean'],
            'verified_auroc_std': metrics['auroc_std'],
            'verified_f1_mean': metrics['f1_mean'],
            'verified_precision_mean': metrics['precision_mean'],
            'verified_recall_mean': metrics['recall_mean'],
            'delta_auroc': delta,
        })

    # ── Summary ─────────────────────────────────────────────────
    if not verification_rows:
        print("\nNo verifications completed.")
        return

    ver_df = pd.DataFrame(verification_rows)

    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    print(ver_df[['state', 'modality', 'model',
                  'original_auroc_mean', 'verified_auroc_mean',
                  'delta_auroc']].to_string(
        index=False, float_format='{:.3f}'.format))

    max_abs_delta = ver_df['delta_auroc'].abs().max()
    print(f"\nMax |Δ AUROC| = {max_abs_delta:.4f}")
    if max_abs_delta < 0.005:
        print("✓ All configurations reproduced within tight tolerance (<0.005)")
    elif max_abs_delta < 0.02:
        print("≈ Minor deviations (<0.02) — likely non-determinism in Optuna / XGBoost.")
    else:
        print("✗ Some configs deviate by ≥0.02 — check n_trials, n_neg_seeds, PCA, l2-norm flags.")

    # ── Save ────────────────────────────────────────────────────
    if args.output is None:
        p = Path(args.results_file)
        output_path = p.parent / f"{p.stem}_verified.csv"
    else:
        output_path = Path(args.output)
    ver_df.to_csv(output_path, index=False)
    print(f"\nVerification results saved to: {output_path}")


if __name__ == "__main__":
    main()