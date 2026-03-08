import os
from typing import Tuple, Optional
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_transforms(img_size: int = 224, augment: bool = False):
    train_tfms = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5) if augment else transforms.Lambda(lambda x: x),
        transforms.RandomRotation(10) if augment else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    eval_tfms = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ]
    train_tfms = [t for t in train_tfms if not isinstance(t, transforms.Lambda)]
    return transforms.Compose(train_tfms), transforms.Compose(eval_tfms)

def get_dataloaders(data_dir: str,
                    batch_size: int = 16,
                    img_size: int = 224,
                    augment: bool = False,
                    num_workers: int = 2) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], list]:
    train_tfms, eval_tfms = get_transforms(img_size, augment)
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tfms)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tfms) if os.path.isdir(test_dir) and len(os.listdir(test_dir)) > 0 else None

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_ds else None

    return train_dl, val_dl, test_dl, train_ds.classes
