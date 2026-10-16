"""
CheXchoNet Patient-Stratified Dataset & Dataloader
Handles train/val/test splits partitioned at the patient level to prevent clinical leakage.
Supports image augmentation and multi-task targets (SLVH, DLV, IVSD, etc.).
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root

class CheXchoNetPatientDataset(Dataset):
    def __init__(self, df, images_dir, target_cols=['slvh'], is_train=False, return_clinical=False):
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.target_cols = target_cols
        self.return_clinical = return_clinical
        
        if self.return_clinical:
            # Precompute clinical feature matrix: [age_norm, sex_code, time_norm]
            age_norm = ((self.df['age'].values.astype(np.float32) - 62.119879) / 16.105383).astype(np.float32)
            sex_code = (self.df['sex'].values == 'M').astype(np.float32)
            
            # Parse days from cxr_time_offset
            days = self.df['cxr_time_offset'].str.extract(r'(-?\d+) days')[0].astype(float).fillna(3767.9).values
            time_norm = ((days.astype(np.float32) - 3767.944321) / 1306.029354).astype(np.float32)
            
            clinical_matrix = np.stack([age_norm, sex_code, time_norm], axis=1)
            self.clinical_tensor = torch.tensor(clinical_matrix, dtype=torch.float32)
        else:
            self.clinical_tensor = None
        
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=7),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485], std=[0.229])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485], std=[0.229])
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['cxr_filename']
        img_path = os.path.join(self.images_dir, img_name)

        image = Image.open(img_path).convert('L')
        image = self.transform(image)
        
        targets = [row[col] for col in self.target_cols]
        target_tensor = torch.tensor(targets, dtype=torch.float32)
        if len(self.target_cols) == 1:
            target_tensor = target_tensor.squeeze(0)

        if self.return_clinical:
            clin_feats = self.clinical_tensor[idx]
            return image, clin_feats, target_tensor

        return image, target_tensor

def get_dataloaders(
    data_dir=os.path.join(_ROOT, 'data/chexchonet'),
    target_cols=['slvh'],
    batch_size=32,
    num_samples=None,
    num_workers=4,
    return_clinical=False
):
    metadata_path = os.path.join(data_dir, 'metadata.csv')
    images_dir = os.path.join(data_dir, 'images')

    df = pd.read_csv(metadata_path)
    df = df.dropna(subset=['patient_id', 'cxr_filename'] + target_cols)

    if num_samples and num_samples < len(df):
        # Patient-level subsample
        patients = df['patient_id'].drop_duplicates().sample(frac=1.0, random_state=42)
        df = df[df['patient_id'].isin(patients)].head(num_samples)

    # Unique patients split
    unique_patients = df['patient_id'].drop_duplicates().values
    np.random.seed(42)
    np.random.shuffle(unique_patients)

    n_total = len(unique_patients)
    n_train = int(0.75 * n_total)
    n_val = int(0.10 * n_total)

    train_pts = set(unique_patients[:n_train])
    val_pts = set(unique_patients[n_train:n_train + n_val])
    test_pts = set(unique_patients[n_train + n_val:])

    train_df = df[df['patient_id'].isin(train_pts)]
    val_df = df[df['patient_id'].isin(val_pts)]
    test_df = df[df['patient_id'].isin(test_pts)]

    train_ds = CheXchoNetPatientDataset(train_df, images_dir, target_cols, is_train=True, return_clinical=return_clinical)
    val_ds = CheXchoNetPatientDataset(val_df, images_dir, target_cols, is_train=False, return_clinical=return_clinical)
    test_ds = CheXchoNetPatientDataset(test_df, images_dir, target_cols, is_train=False, return_clinical=return_clinical)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"Dataset split: Train={len(train_ds)} (pts: {len(train_pts)}), Val={len(val_ds)} (pts: {len(val_pts)}), Test={len(test_ds)} (pts: {len(test_pts)})")
    return train_loader, val_loader, test_loader
