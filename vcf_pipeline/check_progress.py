import pandas as pd
from pathlib import Path
import hashlib
import os

def main():
    root_dir = Path("/Users/admin/Documents/HK-4/TDTT/DA_CK/Code/Data_preprocessing/vcf")
    output_dir = Path("/Users/admin/Documents/HK-4/TDTT/DA_CK/Code/Data_preprocessing/output_vcf")
    splits_csv = output_dir / "vcf_manifest_splits.csv"
    
    if not splits_csv.exists():
        print("vcf_manifest_splits.csv not found!")
        return
        
    df = pd.read_csv(splits_csv)
    print(f"Total videos in splits manifest: {len(df)}")
    
    face_cache_dir = output_dir / "face_cache"
    
    if not face_cache_dir.exists():
        print("face_cache directory does not exist!")
        return
        
    print("Scanning and indexing face_cache directory...")
    existing_crops_by_prefix = {}
    for root, _, files in os.walk(face_cache_dir):
        for f in files:
            if f.endswith(".jpg") and "_f" in f:
                prefix = f.rsplit("_f", 1)[0]
                existing_crops_by_prefix.setdefault(prefix, []).append(f)
                
    print("Indexing complete. Analyzing progress...")
    
    processed_videos = 0
    missing_videos = 0
    total_existing_crops = 0
    
    for idx, row in df.iterrows():
        rel_path = row["relative_path"]
        stem = row["stem"]
        path_hash = hashlib.md5(rel_path.encode("utf-8")).hexdigest()[:8]
        
        prefix = f"{stem}_{path_hash}"
        existing_files = existing_crops_by_prefix.get(prefix, [])
        
        if existing_files:
            processed_videos += 1
            total_existing_crops += len(existing_files)
        else:
            missing_videos += 1
            
    print(f"Processed videos (with at least 1 crop): {processed_videos}")
    print(f"Missing videos (with 0 crops): {missing_videos}")
    print(f"Total existing crop files: {total_existing_crops}")

if __name__ == "__main__":
    main()
