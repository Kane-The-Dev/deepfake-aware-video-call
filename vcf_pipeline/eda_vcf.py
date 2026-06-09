import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_distributions(df, output_dir):
    sns.set_theme(style="whitegrid")
    
    # 1. Label Distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x='label_name', palette='Set2')
    plt.title('Distribution of Real vs Fake Videos')
    plt.xlabel('Label')
    plt.ylabel('Count')
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(output_dir / 'label_distribution.png')
    plt.close()

    # 2. Method Distribution
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(data=df, y='method', hue='label_name', palette='Set2', order=df['method'].value_counts().index)
    plt.title('Distribution of Generation Methods')
    plt.xlabel('Count')
    plt.ylabel('Method')
    plt.tight_layout()
    plt.savefig(output_dir / 'method_distribution.png')
    plt.close()

    # 3. Compression Distribution
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x='compression', hue='label_name', palette='Set2')
    plt.title('Distribution of Video Compressions')
    plt.xlabel('Compression Level')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(output_dir / 'compression_distribution.png')
    plt.close()

    # 4. Duration and FPS Distribution
    if 'duration_sec' in df.columns and 'fps' in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.histplot(data=df, x='duration_sec', bins=30, kde=True, ax=axes[0], color='skyblue')
        axes[0].set_title('Video Duration (Seconds) Distribution')
        axes[0].set_xlabel('Duration (sec)')
        
        sns.histplot(data=df, x='fps', bins=20, kde=False, ax=axes[1], color='salmon')
        axes[1].set_title('Video FPS Distribution')
        axes[1].set_xlabel('FPS')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'video_properties_distribution.png')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Exploratory Data Analysis for VCF Dataset")
    parser.add_argument("--manifest", type=str, required=True, help="Path to vcf_manifest.csv")
    parser.add_argument("--splits", type=str, required=False, help="Path to vcf_manifest_splits.csv")
    parser.add_argument("--output", type=str, required=True, help="Output directory for EDA plots")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        print(f"Error: Manifest not found at {manifest_path}")
        return

    df = pd.read_csv(manifest_path)
    print(f"Loaded {len(df)} records from {manifest_path}")
    
    plot_distributions(df, output_dir)
    print(f"Saved distribution plots to {output_dir}")

    # Analyze splits if provided
    if args.splits:
        splits_path = Path(args.splits)
        if splits_path.exists():
            splits_df = pd.read_csv(splits_path)
            plt.figure(figsize=(6, 4))
            ax = sns.countplot(data=splits_df, x='split', hue='label_name', palette='Set2')
            plt.title('Data Distribution across Train/Val/Test Splits')
            plt.xlabel('Split')
            plt.ylabel('Count')
            plt.tight_layout()
            plt.savefig(output_dir / 'split_distribution.png')
            plt.close()
            print("Saved split distribution plot.")

            summary = splits_df.groupby(['split', 'label_name']).size().unstack(fill_value=0)
            print("\nSplit Summary:")
            print(summary)

if __name__ == "__main__":
    main()
