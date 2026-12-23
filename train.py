# Train on public OCTMNIST data. Run this before deploying the app.
import argparse
import hashlib
import json
from pathlib import Path
import random
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import LABELS, OCTDataset, RetinaCNN, image_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'octmnist_64.npz'
OUT = ROOT / 'artifacts'
URL = 'https://zenodo.org/records/10519652/files/octmnist_64.npz?download=1'
MD5 = 'e229e9440236b774d9f0dfef9d07bdaf'
DINO_ID = 'facebook/dinov2-small'


def checksum(path):
    md5 = hashlib.md5()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            md5.update(chunk)
    return md5.hexdigest()


def download_data():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        print('Downloading OCTMNIST 64x64 from Zenodo (first run only)...', flush=True)
        temporary = DATA.with_suffix('.part')
        try:
            urllib.request.urlretrieve(URL, temporary)
            if checksum(temporary) != MD5:
                raise ValueError('Downloaded dataset checksum does not match.')
            temporary.replace(DATA)
        finally:
            temporary.unlink(missing_ok=True)
    if checksum(DATA) != MD5:
        raise ValueError(f'Invalid dataset checksum. Remove {DATA} and download again.')


def sample_split(images, labels, limit, seed):
    labels = labels.reshape(-1)
    indices = np.arange(len(labels))
    if 0 < limit < len(labels):
        indices, _ = train_test_split(indices, train_size=limit,
                                      stratify=labels, random_state=seed)
        indices = np.sort(indices)
    return images[indices], labels[indices], indices


def read_data(train_size, val_size, seed):
    # Keep the publisher's original splits. Never sample from test for training.
    download_data()
    splits = {}
    with np.load(DATA, allow_pickle=False) as data:
        for split, limit in [('train', train_size), ('val', val_size), ('test', 0)]:
            splits[split] = sample_split(data[f'{split}_images'],
                                         data[f'{split}_labels'], limit, seed)
    return splits


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_loader(dataset, batch_size, shuffle=False, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0)


def dino_datasets(splits, device, batch_size):
    # Optional: use the pretrained foundation model as a frozen feature extractor.
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(DINO_ID, use_fast=False)
    encoder = AutoModel.from_pretrained(DINO_ID).to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    datasets = {}
    for split, (images, labels, _) in splits.items():
        embeddings = []
        print(f'Extracting DINOv2 embeddings: {split} ({len(images)} images)', flush=True)
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = [Image.fromarray(im).convert('RGB')
                         for im in images[start:start + batch_size]]
                inputs = processor(images=batch, return_tensors='pt')
                inputs = {key: value.to(device) for key, value in inputs.items()}
                outputs = encoder(**inputs)
                # The CLS token is a learned representation of the entire image.
                embeddings.append(outputs.last_hidden_state[:, 0, :].cpu())
        datasets[split] = TensorDataset(torch.cat(embeddings),
                                        torch.tensor(labels, dtype=torch.long))
    return datasets, encoder.config.hidden_size


def evaluate(model, loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    actual, predicted = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            # Weighted cross-entropy averages by the sum of class weights.
            weight = loss_function.weight[labels].sum().item()
            total_loss += loss_function(logits, labels).item() * weight
            total_weight += weight
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
    return total_loss / total_weight, actual, predicted


def fit(model, loaders, train_labels, epochs, device, learning_rate):
    # Class weights reduce the effect of an imbalanced training dataset.
    counts = np.bincount(train_labels, minlength=len(LABELS))
    if np.any(counts == 0):
        raise ValueError('Training subset must contain all four classes.')
    weights = torch.tensor(len(train_labels) / (len(LABELS) * counts),
                           dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=weights)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0
        for images, labels in loaders['train']:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            weight = weights[labels].sum().item()
            total_loss += loss.item() * weight
            total_weight += weight

        val_loss, actual, predicted = evaluate(model, loaders['val'], loss_function, device)
        val_f1 = f1_score(actual, predicted, labels=list(range(len(LABELS))),
                          average='macro', zero_division=0)
        history.append({'epoch': epoch, 'train_loss': total_loss / total_weight,
                        'val_loss': val_loss, 'val_macro_f1': val_f1})
        print(f'Epoch {epoch}: train loss {history[-1]["train_loss"]:.3f}, '
              f'validation loss {val_loss:.3f}, validation F1 {val_f1:.3f}', flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}

    # Select the checkpoint on validation F1, then evaluate test once.
    model.load_state_dict(best_state)
    test_loss, actual, predicted = evaluate(model, loaders['test'], loss_function, device)
    ids = list(range(len(LABELS)))
    metrics = {
        'accuracy': float(accuracy_score(actual, predicted)),
        'macro_f1': float(f1_score(actual, predicted, labels=ids,
                                  average='macro', zero_division=0)),
        'test_loss': float(test_loss),
        'best_epoch': best_epoch,
        'best_val_macro_f1': float(best_f1),
        'confusion_matrix': confusion_matrix(actual, predicted, labels=ids).tolist(),
        'classification_report': classification_report(actual, predicted, labels=ids,
                                                         target_names=LABELS,
                                                         output_dict=True, zero_division=0),
    }
    return best_state, pd.DataFrame(history), metrics


def save_test_examples(splits, out):
    images, labels, indices = splits['test']
    selected = np.concatenate([np.flatnonzero(labels == i)[:3] for i in range(len(LABELS))])
    np.savez_compressed(out / 'examples.npz', images=images[selected],
                        labels=labels[selected], indices=indices[selected])
    rows = []
    for image, label, index in zip(images, labels, indices):
        rows.append({'test_index': int(index), 'label': LABELS[int(label)],
                     **image_features(image)})
    pd.DataFrame(rows).to_csv(out / 'test_features.csv', index=False)


def split_signature(splits):
    digest = hashlib.sha256(MD5.encode())
    for split in ['train', 'val', 'test']:
        digest.update(np.asarray(splits[split][2], dtype='<i8').tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['cnn', 'dinov2'], default='cnn')
    parser.add_argument('--train-size', type=int, default=3000, help='0 = all')
    parser.add_argument('--val-size', type=int, default=600, help='0 = all')
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or min(args.train_size, args.val_size) < 0:
        parser.error('Use positive epochs and batch size, and nonnegative subset sizes.')
    seed_everything(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f'Training on {device}', flush=True)
    splits = read_data(args.train_size, args.val_size, args.seed)
    if args.model == 'cnn':
        datasets = {name: OCTDataset(images, labels)
                    for name, (images, labels, _) in splits.items()}
        model = RetinaCNN()
    else:
        datasets, hidden_size = dino_datasets(splits, device, args.batch_size)
        model = nn.Linear(hidden_size, len(LABELS))  # Train only this layer.
    loaders = {name: make_loader(dataset, args.batch_size, name == 'train', args.seed)
               for name, dataset in datasets.items()}
    state, history, metrics = fit(model, loaders, splits['train'][1], args.epochs,
                                  device, learning_rate=0.001)
    metrics.update({'model': args.model, 'seed': args.seed, 'epochs': args.epochs,
                    'batch_size': args.batch_size, 'learning_rate': 0.001,
                    'dataset': 'OCTMNIST 64x64', 'dataset_md5': MD5,
                    'split_signature': split_signature(splits),
                    'torch_version': str(torch.__version__), 'device': str(device),
                    'split_sizes': {name: len(values[1]) for name, values in splits.items()},
                    'class_counts': {name: dict(zip(LABELS, np.bincount(values[1],
                                         minlength=len(LABELS)).tolist()))
                                     for name, values in splits.items()}})
    if args.model == 'dinov2':
        metrics['pretrained_encoder'] = DINO_ID
        metrics['adaptation'] = 'Frozen encoder; trained linear head only'
    OUT.mkdir(exist_ok=True)
    torch.save(state, OUT / f'{args.model}.pt')
    history.to_csv(OUT / f'{args.model}_history.csv', index=False)
    (OUT / f'{args.model}_metrics.json').write_text(json.dumps(metrics, indent=2))
    save_test_examples(splits, OUT)
    print(f'Test accuracy: {metrics["accuracy"]:.3f}; macro F1: {metrics["macro_f1"]:.3f}')
    print(f'Saved trained weights and results in {OUT}')


if __name__ == '__main__':
    main()
