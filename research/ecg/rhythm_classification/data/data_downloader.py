from pathlib import Path
import os
import subprocess

# ============================
# CONFIG: Change this path
# ============================
base_dir = str(Path(__file__).resolve().parents[1])
DOWNLOAD_DIR =  os.path.join(base_dir, "datasets")

# Create directory if not exists
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# ============================
# S3 DATASETS LIST
# ============================
datasets = [
    "s3://physionet-open/mitdb/1.0.0/",
    "s3://physionet-open/afdb/1.0.0/",
    "s3://physionet-open/shdb-af/1.0.1/",
    "s3://physionet-open/ltafdb/1.0.0/",
    "s3://physionet-open/cpsc2021/1.0.0/",
    "s3://physionet-open/ptb-xl/1.0.3/"
]

# ============================
# DOWNLOAD FUNCTION
# ============================
def download_dataset(s3_path):
    dataset_name = s3_path.split("/")[-3]  # Extract dataset name
    local_path = os.path.join(DOWNLOAD_DIR, dataset_name)

    os.makedirs(local_path, exist_ok=True)

    command = [
        "aws", "s3", "sync",
        "--no-sign-request",
        s3_path,
        local_path
    ]

    print(f"\nDownloading: {dataset_name}")
    print(f"From: {s3_path}")
    print(f"To  : {local_path}\n")

    try:
        subprocess.run(command, check=True)
        print(f"Completed: {dataset_name}")
    except subprocess.CalledProcessError as e:
        print(f"Failed: {dataset_name}")
        print(e)


# ============================
# MAIN EXECUTION
# ============================
if __name__ == "__main__":
    print("=" * 60)
    print("   PHYSIONET ECG DATASET DOWNLOADER")
    print("=" * 60)

    for ds in datasets:
        download_dataset(ds)

    print("\nAll downloads completed!")
