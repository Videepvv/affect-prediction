#!/usr/bin/env python
"""
Wrapper script to run multimodal_binary_optuna_ablation.py for all window sizes.

Usage:
    python scripts/run_all_ablations.py
    python scripts/run_all_ablations.py --n-trials 100 --n-jobs 64
    python scripts/run_all_ablations.py --windows 10s 20s  # specific windows only
    python scripts/run_all_ablations.py --sequential  # run one at a time
"""

import subprocess
import sys
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

# Available window sizes
WINDOW_FILES = {
    '5s': 'rawdata/merged/reports_agg_5s_windows_transcripts_openface.csv',
    '10s': 'rawdata/merged/reports_agg_10s_windows_transcripts_openface.csv',
    '20s': 'rawdata/merged/reports_agg_20s_windows_transcripts_openface.csv',
    '30s': 'rawdata/merged/reports_agg_30s_windows_transcripts_openface.csv',
}


def run_ablation(window_size: str, file_path: str, extra_args: list) -> dict:
    """Run ablation for a single window size."""
    script_path = Path(__file__).parent / 'multimodal_binary_optuna_ablation.py'
    
    cmd = [
        sys.executable,
        '-u',  # Unbuffered output for real-time progress
        str(script_path),
        file_path,
    ] + extra_args
    
    start_time = datetime.now()
    print(f"\n{'='*60}")
    print(f"[{start_time.strftime('%H:%M:%S')}] Starting: {window_size}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd, capture_output=False)
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    return {
        'window': window_size,
        'exit_code': result.returncode,
        'duration': duration,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run multimodal ablation experiments for all window sizes"
    )
    parser.add_argument(
        "--windows", nargs='+', choices=list(WINDOW_FILES.keys()),
        default=list(WINDOW_FILES.keys()),
        help="Window sizes to process (default: all)"
    )
    parser.add_argument(
        "--sequential", action="store_true",
        help="Run sequentially instead of in parallel"
    )
    parser.add_argument(
        "--n-trials", type=int, default=25,
        help="Number of Optuna trials per config (default: 25)"
    )
    parser.add_argument(
        "--n-jobs", type=int, default=24,
        help="Number of parallel Optuna jobs per window (default: 24, total ~96 with 4 windows)"
    )
    parser.add_argument(
        "--n-seeds-search", type=int, default=3,
        help="Seeds during search (default: 3)"
    )
    parser.add_argument(
        "--n-seeds-final", type=int, default=5,
        help="Seeds for final eval (default: 5)"
    )
    parser.add_argument(
        "--states", nargs='+', default=None,
        help="Target states (default: all)"
    )
    parser.add_argument(
        "--no-separate-face", action="store_true",
        help="Disable face_emb/face_au separation"
    )
    parser.add_argument(
        "--l2-normalize", action="store_true",
        help="L2-normalize each modality vector before concatenation"
    )
    parser.add_argument(
        "--timeout", type=int, default=480,
        help="Timeout in seconds per Optuna search (default: 480 = 8 min)"
    )
    
    args = parser.parse_args()
    
    # Build extra args to pass through
    extra_args = [
        '--n-trials', str(args.n_trials),
        '--n-jobs', str(args.n_jobs),
        '--n-seeds-search', str(args.n_seeds_search),
        '--n-seeds-final', str(args.n_seeds_final),
        '--timeout', str(args.timeout),
    ]
    if args.states:
        extra_args.extend(['--states'] + args.states)
    if args.no_separate_face:
        extra_args.append('--no-separate-face')
    if args.l2_normalize:
        extra_args.append('--l2-normalize')
    
    # Get files to process
    files_to_run = [(w, WINDOW_FILES[w]) for w in args.windows]
    
    print("="*60)
    print("MULTIMODAL ABLATION - ALL WINDOW SIZES")
    print("="*60)
    print(f"Windows: {args.windows}")
    print(f"Optuna trials: {args.n_trials}")
    print(f"Parallel jobs: {args.n_jobs}")
    print(f"Face separation: {'disabled' if args.no_separate_face else 'enabled (face_emb + face_au)'}")
    print(f"L2 modality normalization: {'enabled' if args.l2_normalize else 'disabled'}")
    print(f"Timeout per search: {args.timeout}s ({args.timeout//60} min)")
    print(f"Mode: {'sequential' if args.sequential else 'parallel (all windows at once)'}")
    print("="*60)
    
    start_all = datetime.now()
    results = []
    
    if args.sequential:
        # Run one window at a time
        for window, file_path in files_to_run:
            result = run_ablation(window, file_path, extra_args)
            results.append(result)
    else:
        # Run all windows in parallel (each gets its own process)
        print(f"\nLaunching {len(files_to_run)} windows in parallel...")
        with ProcessPoolExecutor(max_workers=len(files_to_run)) as executor:
            futures = {
                executor.submit(run_ablation, window, file_path, extra_args): window
                for window, file_path in files_to_run
            }
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"\n>>> Completed: {result['window']} in {result['duration']}")
    
    end_all = datetime.now()
    total_duration = end_all - start_all
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for r in results:
        status = "✓" if r['exit_code'] == 0 else "✗"
        print(f"  {status} {r['window']}: {r['duration']} (exit: {r['exit_code']})")
    print(f"\nTotal time: {total_duration}")
    
    # Check for failures
    failures = [r for r in results if r['exit_code'] != 0]
    if failures:
        print(f"\n⚠ {len(failures)} window(s) failed!")
        sys.exit(1)
    else:
        print("\n✓ All windows completed successfully!")


if __name__ == "__main__":
    main()
