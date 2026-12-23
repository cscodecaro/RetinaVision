# Image preprocessing, quantitative features and a small PyTorch CNN.
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset

LABELS = ['CNV', 'DME', 'Drusen', 'Normal']
SIZE = 64


def prepare_image(image):
    # Match the grayscale, square format used by OCTMNIST.
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = ImageOps.fit(image.convert('L'), (SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.array(image, dtype=np.uint8)


def image_tensor(image):
    pixels = prepare_image(image).astype(np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)  # [1, 64, 64]


def image_features(image):
    pixels = prepare_image(image).astype(np.float32) / 255.0
    # Simple image descriptors, not clinically validated biomarkers.
    horizontal = np.abs(np.diff(pixels, axis=1)).mean()
    vertical = np.abs(np.diff(pixels, axis=0)).mean()
    return {
        'Mean intensity': float(pixels.mean()),
        'Contrast (SD)': float(pixels.std()),
        'Edge strength': float((horizontal + vertical) / 2),
    }


class OCTDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = np.asarray(labels).reshape(-1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return image_tensor(self.images[index]), int(self.labels[index])


class RetinaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, len(LABELS)),
        )

    def forward(self, x):
        return self.network(x)  # Raw logits for CrossEntropyLoss.


def load_cnn(path):
    model = RetinaCNN()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    return model


def predict(model, image):
    model.eval()
    with torch.no_grad():
        logits = model(image_tensor(image).unsqueeze(0))
        return torch.softmax(logits, dim=1)[0].cpu().numpy()
