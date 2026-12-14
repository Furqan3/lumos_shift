"""Step 4: the baseline classifier (plan A.3 and A.4).

A ResNet-18 pretrained on ImageNet, with the last layer replaced for 3 classes
(Normal, Osteopenia, Osteoporosis). The same network later produces the
embeddings and softmax outputs that every detector in Parts C and D uses.

Training is in two phases, as the plan says:
  1. frozen backbone: only the new last layer learns (a few epochs)
  2. fine-tune everything at a low learning rate

The pretrained weights come from the local torch cache, so no internet is needed.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = 0.449  # for grayscale repeated to 3 channels, a single mean and std is fine
IMAGENET_STD = 0.226
# Cached ImageNet weights (torchvision IMAGENET1K_V1 files, in the local torch cache).
BACKBONE_WEIGHTS = {
    "resnet18": "resnet18-f37072fd.pth",
    "resnet34": "resnet34-b627a593.pth",
    "resnet50": "resnet50-0676ba61.pth",
    "efficientnet_b4": "efficientnet_b4_rwightman-23ab8bcd.pth",
}


def get_head(model):
    """The final Linear layer: `fc` for ResNets, the last item of `classifier` for EfficientNet."""
    return model.fc if hasattr(model, "fc") else model.classifier[-1]


def set_head(model, num_classes):
    """Replace the final Linear layer with a new one for num_classes (keeps any dropout before it)."""
    head = get_head(model)
    new = nn.Linear(head.in_features, num_classes)
    if hasattr(model, "fc"):
        model.fc = new
    else:
        model.classifier[-1] = new


def load_backbone(arch="resnet18", num_classes=3, pretrained=True):
    """ImageNet-pretrained torchvision backbone with a new last layer for num_classes."""
    if arch not in BACKBONE_WEIGHTS:
        raise ValueError(f"unknown arch {arch!r}; choose from {sorted(BACKBONE_WEIGHTS)}")
    model = getattr(torchvision.models, arch)(weights=None)
    if pretrained:
        path = os.path.join(os.path.expanduser("~/.cache/torch/hub/checkpoints"), BACKBONE_WEIGHTS[arch])
        if not os.path.exists(path):
            raise FileNotFoundError(f"cached {arch} weights not found: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    set_head(model, num_classes)
    return model


def load_resnet18(num_classes=3, pretrained=True):
    return load_backbone("resnet18", num_classes, pretrained)


def to_input(batch_np):
    """(N, H, W) float in [0, 1] -> (N, 3, H, W) normalised tensor.

    X-rays are single-channel, but the network expects three channels.
    Repeating the channel keeps the pretrained first layer useful.
    """
    x = torch.from_numpy(np.ascontiguousarray(batch_np)).float().unsqueeze(1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x.repeat(1, 3, 1, 1)


def augment(batch_np, rng, max_shift=8):
    """Training-only augmentation: random small shift and random brightness/contrast.

    Deliberately NO horizontal flip: flipping a lumbar spine changes its anatomy
    and would teach the model a wrong picture.
    """
    out = np.empty_like(batch_np)
    pad = max_shift
    n, h, w = batch_np.shape
    for i in range(n):
        padded = np.pad(batch_np[i], pad, mode="edge")
        dy, dx = rng.integers(0, 2 * pad + 1, size=2)
        img = padded[dy:dy + h, dx:dx + w]
        img = img * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)
        out[i] = np.clip(img, 0.0, 1.0)
    return out


def _batches(n, batch_size, rng=None):
    order = np.arange(n)
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


def train(model, images, labels, val_images, val_labels, cfg, seed, log=print):
    """Train in two phases. Returns the model with the best validation weights loaded."""
    mc = cfg["model"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state = -1.0, None

    def run_epoch(opt, train_mode):
        model.train(train_mode)
        total, correct, loss_sum = 0, 0, 0.0
        idx_iter = _batches(len(images), mc["batch_size"], rng if train_mode else None)
        for idx in idx_iter:
            batch = images[idx]
            if train_mode and mc.get("augment", False):
                batch = augment(batch, rng)
            x = to_input(batch)
            y = torch.from_numpy(labels[idx]).long()
            with torch.set_grad_enabled(train_mode):
                logits = model(x)
                loss = loss_fn(logits, y)
                if train_mode:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(idx)
        return loss_sum / total, correct / total

    def evaluate():
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(val_images), 64):
                preds.append(model(to_input(val_images[start:start + 64])).argmax(1).numpy())
        preds = np.concatenate(preds)
        return float((preds == val_labels).mean())

    # phase 1: only the new last layer learns
    for p in model.parameters():
        p.requires_grad = False
    for p in get_head(model).parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(get_head(model).parameters(), lr=mc["lr"] * 10, weight_decay=mc["weight_decay"])
    for epoch in range(mc["frozen_epochs"]):
        loss, acc = run_epoch(opt, True)
        val = evaluate()
        log(f"[frozen {epoch + 1}/{mc['frozen_epochs']}] loss {loss:.3f} train-acc {acc:.3f} val-acc {val:.3f}")
        if val > best_acc:
            best_acc, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}

    # phase 2: fine-tune everything
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    for epoch in range(mc["finetune_epochs"]):
        loss, acc = run_epoch(opt, True)
        val = evaluate()
        log(f"[finetune {epoch + 1}/{mc['finetune_epochs']}] loss {loss:.3f} train-acc {acc:.3f} val-acc {val:.3f}")
        if val > best_acc:
            best_acc, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    log(f"best validation accuracy: {best_acc:.3f}")
    return model


def embed(model, images, batch_size=64):
    """Return (features, probabilities) for every image.

    features: penultimate layer, shape (N, 512). Used by the embedding detectors.
    probabilities: softmax over the 3 classes, shape (N, 3). Used by BBSD and BBSE.
    """
    model.eval()
    feats, probs = [], []
    body = nn.Sequential(*list(model.children())[:-1])  # everything before the final layer
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = to_input(images[start:start + batch_size])
            f = body(x).flatten(1)
            feats.append(f.numpy())
            probs.append(torch.softmax(get_head(model)(f), dim=1).numpy())
    return np.concatenate(feats), np.concatenate(probs)
