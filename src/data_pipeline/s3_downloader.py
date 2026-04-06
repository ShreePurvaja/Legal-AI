import boto3
from botocore import UNSIGNED
from botocore.config import Config
import os
import random
import time
from pathlib import Path

# Configuration
BUCKET = "indian-high-court-judgments"
YEARS = ["2020", "2021", "2022", "2023", "2024", "2025"]
TARGET_BENCHES = ["highcourtofkerala", "gujarathc", "calcutta_appellate_side", "kashmirhc", "jaipur", "phhc"]
MAX_PER_BENCH_PER_YEAR = 50  # Maximum PDFs to download per bench per year
BASE_FOLDER = "court_dataset_sample"
SLEEP_BETWEEN_DOWNLOADS = 0.5  # seconds to be nice to the server

# Connect to S3 (public bucket, no credentials needed)
s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

def get_all_keys_with_prefix(prefix):
    """Get all object keys under a prefix with pagination"""
    all_keys = []
    paginator = s3.get_paginator('list_objects_v2')
    
    try:
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            if 'Contents' in page:
                for obj in page['Contents']:
                    all_keys.append(obj['Key'])
        print(f"  Found {len(all_keys)} objects under {prefix}")
    except Exception as e:
        print(f"  Error listing {prefix}: {e}")
    
    return all_keys

def extract_bench_from_key(key):
    """Safely extract bench name from S3 key"""
    parts = key.split('/')
    for part in parts:
        if part.startswith('bench='):
            return part.replace('bench=', '')
    return None

def download_file(key, local_path):
    """Download a file with error handling"""
    try:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        s3.download_file(BUCKET, key, local_path)
        return True
    except Exception as e:
        print(f"    ❌ Failed to download {key}: {e}")
        return False

def main():
    print("🚀 Starting selective download of Indian High Court Judgments")
    print(f"Target benches: {TARGET_BENCHES}")
    print(f"Years: {YEARS}")
    print(f"Max per bench/year: {MAX_PER_BENCH_PER_YEAR}")
    print("-" * 50)
    
    total_downloaded = 0
    
    for year in YEARS:
        # First, get ALL keys for this year (with pagination)
        year_prefix = f"data/pdf/year={year}/"
        print(f"\n📅 Scanning year: {year}")
        
        all_keys = get_all_keys_with_prefix(year_prefix)
        
        # Group keys by bench
        bench_to_keys = {bench: [] for bench in TARGET_BENCHES}
        
        for key in all_keys:
            if not key.endswith('.pdf'):
                continue
                
            bench = extract_bench_from_key(key)
            if bench in TARGET_BENCHES:
                bench_to_keys[bench].append(key)
        
        # Download sample from each bench
        for bench, keys in bench_to_keys.items():
            if not keys:
                print(f"  ⏭️  No files for bench: {bench}")
                continue
                
            print(f"  ⚖️  Bench: {bench} - {len(keys)} total files")
            
            # Randomly sample
            sample_size = min(MAX_PER_BENCH_PER_YEAR, len(keys))
            sampled_keys = random.sample(keys, sample_size)
            
            print(f"     Downloading {sample_size} files...")
            
            for key in sampled_keys:
                filename = key.split('/')[-1]
                
                # Create save path: BASE_FOLDER/year/bench/filename
                save_path = os.path.join(BASE_FOLDER, year, bench)
                local_path = os.path.join(save_path, filename)
                
                # Skip if already downloaded
                if os.path.exists(local_path):
                    print(f"    ⏩ Skipping {filename} (already exists)")
                    continue
                
                print(f"    ⬇️  Downloading {filename}")
                if download_file(key, local_path):
                    total_downloaded += 1
                
                # Small delay to be nice
                time.sleep(SLEEP_BETWEEN_DOWNLOADS)
    
    print("\n" + "=" * 50)
    print(f"✅ Download completed! Total files downloaded: {total_downloaded}")
    print(f"📁 Files saved in: {BASE_FOLDER}/")

if __name__ == "__main__":
    main()