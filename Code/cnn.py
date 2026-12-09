"""
Nille: convolutional neural networks, training loop and saved outputs.

LLM Assisted (Claude) lvl 3: adapt this tag to the format required by the
course's LLM usage guidelines, and make sure every function is tested and
understood before handing in.

Built on the shared modules, so that the CNN sees the same images and is
saved in the same format as the other methods:
    data_utils.load_split / load_image   split.csv, labels, EXIF rotation, centre crop
    evaluate.save_predictions            results/predictions/<name>.npz with
                                         y_true, y_pred, y_proba, class_names,
                                         n_params, train_time, test_files

Models:
    SmallCNN        trained from scratch; head="gap" (global average pooling)
                    or head="dense" (flatten + dense layer), the trade-off of
                    Table 10.2 in the lecture notes
    make_resnet18   ResNet-18 pretrained on ImageNet with a new output layer
                    (transfer learning)

Usage (from the Code folder):
    from cnn import *
    df, class_names = load_split()
    loaders = make_loaders(df, img_size=128)
    model = SmallCNN(len(class_names), img_size=128)
    model, history, train_time = train_model(model, loaders["train"], loaders["val"], lr=1e-3)
    save_cnn_predictions("cnn_small", model, loaders["test"], df, class_names, train_time)
"""
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from data_utils import RESULTS_DIR, SEED, _resolve, load_image, load_split, split_files  # noqa: F401
from evaluate import save_predictions

MODEL_DIR = RESULTS_DIR / "models"
BEST_PARAMS = RESULTS_DIR / "cnn_best_params.json"

# Mean and std of ImageNet, needed for the pretrained ResNet (harmless for SmallCNN)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed=SEED):
    """Seed python, numpy and torch so that runs can be reproduced. LLM Assisted"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Use a GPU (CUDA or Apple MPS) if there is one, otherwise the CPU. LLM Assisted"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def make_transforms(img_size=128, augment=True):
    """
    Transforms applied after data_utils.load_image.

    Validation/test images are only converted to normalized tensors, so they are
    exactly the centre crops the other models see. Training images are loaded
    15% larger and get random crops, flips and small colour changes (data
    augmentation).
    LLM Assisted
    """
    to_tensor = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not augment:
        return transforms.Compose(to_tensor)
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        *to_tensor,
    ])


class SweaterDataset(Dataset):
    """
    Photos of one split, in the same order as data_utils.split_files returns them.
    Each photo is read with data_utils.load_image (EXIF rotation + centre crop).
    LLM Assisted
    """

    def __init__(self, df, split, img_size=128, augment=False):
        rows = df[df["split"] == split]
        self.files = [_resolve(f) for f in rows["file"].astype(str)]
        self.labels = rows["label"].to_numpy()
        self.load_size = int(round(img_size * 1.15)) if augment else img_size
        self.transform = make_transforms(img_size, augment)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.fromarray(load_image(self.files[i], self.load_size))
        return self.transform(img), int(self.labels[i])


def make_loaders(df, img_size=128, batch_size=32, augment=True, num_workers=0,
                 subset=None, seed=SEED):
    """
    DataLoaders for the train, val and test splits. Val and test are not shuffled,
    so the test predictions are in the order of split_files("test").
    LLM Assisted

        Params:
            df (DataFrame): output of data_utils.load_split
            img_size (int): side length of the square input images
            augment (bool): use data augmentation on the training set
            subset (int or None): use only this many training images (for a fast
                                  hyperparameter search on a smaller computer)

        Returns:
            dict with keys "train", "val", "test" -> DataLoader
    """
    if subset is not None:
        train_idx = df.index[df["split"] == "train"]
        if subset < len(train_idx):
            drop = train_idx.difference(df.loc[train_idx].sample(subset, random_state=seed).index)
            df = df.drop(drop)

    g = torch.Generator().manual_seed(seed)  # same shuffling order every run
    return {
        "train": DataLoader(SweaterDataset(df, "train", img_size, augment), batch_size=batch_size,
                            shuffle=True, generator=g, num_workers=num_workers),
        "val": DataLoader(SweaterDataset(df, "val", img_size), batch_size=batch_size,
                          shuffle=False, num_workers=num_workers),
        "test": DataLoader(SweaterDataset(df, "test", img_size), batch_size=batch_size,
                           shuffle=False, num_workers=num_workers),
    }


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------

class SmallCNN(nn.Module):
    """
    CNN trained from scratch.

    Each block is conv(3x3) -> batch norm -> ReLU -> conv(3x3) -> batch norm -> ReLU
    -> maxpool(2), so the image is halved in size and the number of channels grows.
    The head is either
        "gap":   global average pooling (one number per feature map) -> dropout -> linear
        "dense": flatten -> dense(hidden) -> ReLU -> dropout -> linear
    Dropout is only used in the head, after the dense part (lecture notes Sec. 10.9).
    The softmax is in the loss (nn.CrossEntropyLoss), so forward returns logits.
    LLM Assisted

        Params:
            n_classes (int): number of classes
            img_size (int): side length of the input images (needed for the dense head)
            channels (tuple of int): output channels of each block
            head (str): "gap" or "dense"
            hidden (int): width of the dense layer (dense head only)
            dropout (float): dropout probability in the head
    """

    def __init__(self, n_classes, img_size=128, channels=(32, 64, 128, 256), head="gap",
                 hidden=256, dropout=0.3):
        super().__init__()
        if head not in ("gap", "dense"):
            raise ValueError("head must be 'gap' or 'dense'")
        if img_size % 2 ** len(channels):
            raise ValueError(f"img_size must be divisible by {2 ** len(channels)}")
        self.config = dict(n_classes=n_classes, img_size=img_size, channels=tuple(channels),
                           head=head, hidden=hidden)

        blocks, c_in = [], 3
        for c_out in channels:
            blocks += [
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*blocks)

        if head == "gap":
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                      nn.Linear(c_in, n_classes))
        else:
            side = img_size // 2 ** len(channels)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(c_in * side * side, hidden),
                                      nn.ReLU(inplace=True), nn.Dropout(dropout),
                                      nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def expected_n_params(n_classes, img_size=128, channels=(32, 64, 128, 256), head="gap", hidden=256):
    """
    Number of parameters of SmallCNN counted by hand, to test the implementation:
        conv layer:   K (C F^2 + 1)          (lecture notes, Proposition 10.4), F = 3
        batch norm:   2 K                    (scale and shift per channel)
        dense layer:  n_in n_out + n_out
    LLM Assisted
    """
    n, c_in = 0, 3
    for k in channels:
        n += k * (c_in * 9 + 1) + 2 * k      # first conv + BN
        n += k * (k * 9 + 1) + 2 * k         # second conv + BN
        c_in = k
    if head == "gap":
        n += c_in * n_classes + n_classes
    else:
        side = img_size // 2 ** len(channels)
        n += c_in * side * side * hidden + hidden + hidden * n_classes + n_classes
    return n


def test_param_count(**kwargs):
    """Check count_params(SmallCNN) against expected_n_params for both heads. LLM Assisted"""
    for head in ("gap", "dense"):
        model = SmallCNN(head=head, **kwargs)
        n_model, n_hand = count_params(model), expected_n_params(head=head, **kwargs)
        assert n_model == n_hand, f"{head}: model has {n_model}, formula gives {n_hand}"
        print(f"head {head:5s}: {n_model:,} parameters, matches the formula")


def make_resnet18(n_classes, pretrained=True, freeze_backbone=False):
    """
    ResNet-18 (He et al. 2016) with a new last layer for our classes.
    With pretrained=True the weights come from ImageNet (transfer learning).
    With freeze_backbone=True only the new last layer is trained.
    LLM Assisted
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def count_params(model, trainable_only=False):
    """Number of parameters in the model. LLM Assisted"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ----------------------------------------------------------------------------
# Training and prediction
# ----------------------------------------------------------------------------

def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """
    One pass over the loader. Trains if an optimizer is given, otherwise only
    evaluates (model.eval() switches off dropout and uses the running batch-norm
    statistics). Returns the mean loss and the accuracy.
    LLM Assisted
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, lr=1e-3, weight_decay=1e-4,
                epochs=30, patience=5, device=None, seed=SEED, verbose=True):
    """
    Train with AdamW and the cross-entropy loss, with early stopping on the
    validation loss: training stops when the validation loss has not improved
    for `patience` epochs, and the weights of the best epoch are kept.
    LLM Assisted

        Params:
            model (nn.Module): network to train
            lr (float): learning rate
            weight_decay (float): L2 regularization strength (AdamW)
            epochs (int): maximum number of epochs
            patience (int): epochs without improvement before stopping

        Returns:
            model (nn.Module): with the weights of the best epoch
            history (dict): lists train_loss, train_acc, val_loss, val_acc per epoch,
                            and best_epoch
            train_time (float): training time in seconds
    """
    set_seed(seed)
    device = device or get_device()
    model = model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_loss, best_state, bad_epochs = np.inf, None, 0
    t0 = time.perf_counter()
    for epoch in range(epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        for k, v in zip(("train_loss", "train_acc", "val_loss", "val_acc"),
                        (tr_loss, tr_acc, va_loss, va_acc)):
            history[k].append(v)
        if verbose:
            print(f"epoch {epoch + 1:3d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  "
                  f"val loss {va_loss:.3f} acc {va_acc:.3f}")

        if va_loss < best_loss:
            best_loss, bad_epochs = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"early stopping after epoch {epoch + 1}")
                break
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    history["best_epoch"] = int(np.argmin(history["val_loss"])) + 1
    return model, history, train_time


@torch.no_grad()
def predict(model, loader, device=None):
    """
    Predictions on a loader.
    LLM Assisted

        Returns:
            y_true (NDArray): true labels, shape (n,)
            y_pred (NDArray): predicted labels, shape (n,)
            y_proba (NDArray): softmax probabilities, shape (n, n_classes)
    """
    device = device or next(model.parameters()).device
    model.eval()
    y_true, y_proba = [], []
    for X, y in loader:
        y_proba.append(torch.softmax(model(X.to(device)), dim=1).cpu().numpy())
        y_true.append(y.numpy())
    y_true, y_proba = np.concatenate(y_true), np.concatenate(y_proba)
    return y_true, y_proba.argmax(1), y_proba


def grid_search(build_model, train_loader, val_loader, lrs, weight_decays,
                epochs=15, patience=4, device=None, seed=SEED):
    """
    Train one model per (learning rate, weight decay) pair and record the best
    validation accuracy. Only the training and validation data are used.
    LLM Assisted

        Params:
            build_model (callable): returns a new, untrained model
            lrs, weight_decays (list of float): values to try

        Returns:
            val_acc (NDArray): shape (len(lrs), len(weight_decays)), for a heat map
            best (dict): lr, weight_decay, val_acc and best_epoch of the best pair
    """
    val_acc = np.zeros((len(lrs), len(weight_decays)))
    best = {"val_acc": -1}
    for i, lr in enumerate(lrs):
        for j, wd in enumerate(weight_decays):
            _, hist, _ = train_model(build_model(), train_loader, val_loader, lr=lr,
                                     weight_decay=wd, epochs=epochs, patience=patience,
                                     device=device, seed=seed, verbose=False)
            val_acc[i, j] = max(hist["val_acc"])
            print(f"lr {lr:.0e}  weight decay {wd:.0e}  val acc {val_acc[i, j]:.3f}")
            if val_acc[i, j] > best["val_acc"]:
                best = {"lr": lr, "weight_decay": wd, "val_acc": float(val_acc[i, j]),
                        "best_epoch": hist["best_epoch"]}
    return val_acc, best


# ----------------------------------------------------------------------------
# Saving results
# ----------------------------------------------------------------------------

def save_cnn_predictions(name, model, test_loader, df, class_names, train_time, device=None):
    """
    Predict on the test set and save with evaluate.save_predictions, so the CNN
    ends up in results/predictions/<name>.npz next to the other methods.
    The test files are stored too, for showing misclassified photos.
    LLM Assisted

        Returns:
            y_true, y_pred, y_proba (NDArray)
    """
    y_true, y_pred, y_proba = predict(model, test_loader, device)
    save_predictions(name, y_true, y_pred, y_proba, class_names,
                     n_params=count_params(model), train_time=train_time,
                     test_files=split_files("test", df))
    return y_true, y_pred, y_proba


def save_best_params(key, value):
    """Add or update one entry in results/cnn_best_params.json, keeping the others. LLM Assisted"""
    data = load_best_params()
    data[key] = value
    BEST_PARAMS.parent.mkdir(parents=True, exist_ok=True)
    BEST_PARAMS.write_text(json.dumps(data, indent=2))


def load_best_params(key=None):
    """Read results/cnn_best_params.json (all of it, or one entry). LLM Assisted"""
    data = json.loads(BEST_PARAMS.read_text()) if BEST_PARAMS.exists() else {}
    return data if key is None else data[key]


def save_model(model, name):
    """Save the trained weights to results/models/<name>.pt. LLM Assisted"""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")


def load_model(model, name, device=None):
    """Load weights saved by save_model into an untrained model of the same shape. LLM Assisted"""
    model.load_state_dict(torch.load(MODEL_DIR / f"{name}.pt", map_location="cpu"))
    return model.to(device or get_device())
