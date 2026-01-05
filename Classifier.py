import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
from PIL import Image

tile_transform = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

class TileDataset(Dataset):
    def __init__(self, root, transform=None, db_file='embeddings_db.pt'):
        self.root = root
        self.transform = transform
        self.db_file = os.path.join(root, db_file)

        if os.path.exists(self.db_file):
            db = torch.load(self.db_file)
            db_length = len(db['embeddings'])
            print(f'Loaded embeddings for: {root}. Length: {db_length}')
            self.embeddings = db['embeddings']
        else:
            print(f'Embeddings not found for: {root}')
        self.index_to_image = {i: image_name for i, image_name in enumerate(self.embeddings.keys())}

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, index):
        image_name = self.index_to_image[index]
        image_embedding = self.embeddings[image_name]
        return image_embedding, image_name

class CNNClassifier(nn.Module):
    def setup(self):
        self.fc1 = nn.Linear(1536, 2)
        self.fc2 = nn.Linear(2, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)
        return torch.softmax(x, dim=1)

def get_probs(loader, model, device):
    model.eval()
    all_probs = []
    all_tile_names = []

    with torch.no_grad():
        for inputs, tile_names in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            positive_probs = probs[:, 1]
            all_probs.extend(positive_probs.cpu().numpy())
            all_tile_names.extend(tile_names)

    df = pd.DataFrame({
        'tile_name': all_tile_names,
        'value': all_probs
    })
    df.set_index('tile_name', inplace=True)
    return df
