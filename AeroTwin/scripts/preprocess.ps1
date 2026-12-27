$ErrorActionPreference = "Stop"
$Root = "D:\AeroPnn\AeroTwin"
$env:PYTHONPATH = $Root
& "$Root\.venv\Scripts\python.exe" -c "from ml.preprocessing.airfrans_prep import create_reproducible_splits, preprocess_airfrans_subset_to_hdf5; create_reproducible_splits(42); preprocess_airfrans_subset_to_hdf5('scarce', max_train_cases=170, max_val_cases=30, max_test_cases=100, points_per_case=2048, surface_points_per_case=256, seed=42)"
