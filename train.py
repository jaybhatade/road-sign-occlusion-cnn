"""Train on official GTSRB training crops and score paired official test crops."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import GTSRB

from data import SignViews
from model import SignNet


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    tn = fp = fn = tp = correct = 0
    for images, signs, hidden in batches:
        classes, logits = model(images.to(device))
        correct += (classes.argmax(1).cpu() == signs).sum().item()
        predicted = (logits.cpu() >= 0).long()
        counts = torch.bincount(2 * hidden.long() + predicted, minlength=4)
        a, b, c, d = counts.tolist()
        tn, fp, fn, tp = tn + a, fp + b, fn + c, tp + d
    return {
        "test_views": tn + fp + fn + tp,
        "sign_accuracy": correct / (tn + fp + fn + tp),
        "occlusion_precision": tp / max(1, tp + fp),
        "occlusion_recall": tp / max(1, tp + fn),
        "true_positive": tp, "false_positive": fp,
        "false_negative": fn, "true_negative": tn,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("run"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = SignViews(GTSRB(args.data, split="train", download=True), args.seed)
    test = SignViews(GTSRB(args.data, split="test", download=True), args.seed, paired=True)
    batches = DataLoader(train, batch_size=128, shuffle=True)
    model = SignNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, signs, hidden in batches:
            classes, logits = model(images.to(device))
            loss = F.cross_entropy(classes, signs.to(device))
            loss += F.binary_cross_entropy_with_logits(logits, hidden.to(device, torch.float32))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
        print(f"Epoch {epoch + 1}/{args.epochs}  loss {total_loss / len(train):.4f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "model.pt")
    metrics = evaluate(model, DataLoader(test, batch_size=128), device)
    report = json.dumps(dict(seed=args.seed, epochs=args.epochs, train_images=len(train),
                             threshold=0.5, **metrics), indent=2)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
