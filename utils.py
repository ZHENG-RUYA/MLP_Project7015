import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import numpy as np


class FetusDataset(Dataset):
    def __init__(self, file_path, scale_params=None):
        # Read CSV file
        data = pd.read_csv(file_path)

        # Convert labels from text to numbers: Healthy -> 0, Preterm -> 1
        data['Outcome'] = data['Outcome'].map({'Healthy': 0, 'Preterm': 1})

        # First column is label, columns 2-17 are features (16 features total)
        self.features = data.iloc[:, 1:].values.astype(np.float32)
        self.labels = data.iloc[:, 0].values

        # Feature scaling
        if scale_params is None:
            self.mean = np.mean(self.features, axis=0)
            self.std = np.std(self.features, axis=0)
        else:
            self.mean, self.std = scale_params

        # Avoid division by zero
        self.std = np.where(self.std == 0, 1e-8, self.std)
        self.features = (self.features - self.mean) / self.std

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        features = torch.FloatTensor(self.features[idx])
        label = torch.LongTensor([self.labels[idx]])
        return features, label

    def get_scale_params(self):
        return self.mean, self.std


def create_dataloaders(train_file, test_file, batch_size=32):
    # Create training dataset (calculate scaling parameters)
    train_dataset = FetusDataset(train_file)
    scale_params = train_dataset.get_scale_params()

    # Create testing dataset (use training set scaling parameters)
    test_dataset = FetusDataset(test_file, scale_params)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, scale_params