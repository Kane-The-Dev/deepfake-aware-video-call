import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SequenceDeepfakeDataset(Dataset):
    """
    Spatio-Temporal Dataset for EfficientNet-B0 + Temporal Aggregation.
    Loads sequences of face crops for each video to support temporal modeling.
    """
    def __init__(self, manifest_path, base_dir, seq_len=10, transform=None):
        self.base_dir = base_dir
        self.seq_len = seq_len
        self.transform = transform
        
        # Load face crops manifest
        df = pd.read_csv(manifest_path)
        
        # Group by video to form sequences
        self.video_groups = []
        for vid, group in df.groupby('source_video'):
            # Sort by frame index to maintain temporal order
            group = group.sort_values('frame_idx')
            crop_paths = group['crop_path'].tolist()
            label = group['label'].iloc[0] # 0 for real, 1 for fake
            
            # Pad or truncate to seq_len
            if len(crop_paths) >= seq_len:
                # Evenly sample seq_len frames
                indices = np.linspace(0, len(crop_paths) - 1, seq_len, dtype=int)
                selected_crops = [crop_paths[i] for i in indices]
            else:
                # Pad by repeating the last frame if not enough
                selected_crops = crop_paths + [crop_paths[-1]] * (seq_len - len(crop_paths))
                
            self.video_groups.append({
                'video_name': vid,
                'crops': selected_crops,
                'label': label
            })

    def __len__(self):
        return len(self.video_groups)

    def __getitem__(self, idx):
        item = self.video_groups[idx]
        label = item['label']
        
        frames = []
        for crop_rel_path in item['crops']:
            img_path = os.path.join(self.base_dir, crop_rel_path)
            # Read image
            image = cv2.imread(img_path)
            if image is None:
                # Fallback to zero tensor if corrupted (rare, but safe)
                frames.append(torch.zeros(3, 224, 224))
                continue
                
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            else:
                # Default ToTensor logic if no transform provided
                image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
                
            frames.append(image)
            
        # Stack into [Seq_len, C, H, W]
        sequence_tensor = torch.stack(frames)
        return sequence_tensor, torch.tensor(label, dtype=torch.float32)

def get_web_conference_augmentations(img_size=224):
    """
    Data Augmentations tailored for Real-Time Web Demo conditions.
    Simulates webcam noise, low bandwidth compression, and poor lighting.
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        
        # Web / Compression artifacts
        A.OneOf([
            A.ImageCompression(quality_lower=30, quality_upper=80, p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.4),
        
        # Webcam Sensor Noise / Lighting
        A.OneOf([
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
        ], p=0.4),
        
        # Coarse Dropout to force attention away from obvious artifacts
        A.CoarseDropout(max_holes=8, max_height=16, max_width=16, 
                        min_holes=2, min_height=8, min_width=8, p=0.2),
                        
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_balanced_dataloader(dataset, batch_size=16, num_workers=4):
    """
    Creates a DataLoader with WeightedRandomSampler to handle the 4:1 Fake/Real ratio.
    """
    labels = [item['label'] for item in dataset.video_groups]
    
    # Calculate weights: Weight for class i = 1.0 / count_i
    class_counts = pd.Series(labels).value_counts().to_dict()
    weights = [1.0 / class_counts[label] for label in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    return loader
