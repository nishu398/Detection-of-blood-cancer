import os, argparse, json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from data import get_dataloaders
from mymodel import build_model

def train_one_epoch(model, dl, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in tqdm(dl, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total

@torch.no_grad()
def eval_one_epoch(model, dl, criterion, device, classes):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets = [], []
    for x, y in tqdm(dl, desc="Val", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(y.cpu().tolist())
    report = classification_report(all_targets, all_preds, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(all_targets, all_preds).tolist()
    acc = correct / total if total else 0.0
    return running_loss / total if total else 0.0, acc, report, cm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="dataset/ with train/ val/ test/")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--augment", action="store_true", help="use stronger augmentation")
    ap.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    args = ap.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, test_dl, classes = get_dataloaders(args.data_dir, args.batch_size, args.img_size, args.augment)
    num_classes = len(classes)

    model = build_model(num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc, best_path = 0.0, None
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_dl, criterion, optimizer, device)
        val_loss, val_acc, report, cm = eval_one_epoch(model, val_dl, criterion, device, classes)
        scheduler.step()

        print(f"Epoch {epoch}: train_loss={tr_loss:.4f} acc={tr_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")
        metrics = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "classes": classes,
            "classification_report": report,
            "confusion_matrix": cm
        }
        with open(os.path.join("runs", f"metrics_epoch_{epoch}.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(args.checkpoint_dir, "best.pt")
            torch.save({
                "model_state": model.state_dict(),
                "classes": classes,
                "img_size": args.img_size
            }, best_path)
            print(f"Saved new best to {best_path} (val_acc={best_acc:.4f})")

    print("Training complete.")
    if test_dl:
        test_loss, test_acc, report, cm = eval_one_epoch(model, test_dl, criterion, device, classes)
        print(f"TEST: loss={test_loss:.4f} acc={test_acc:.4f}")

if __name__ == "__main__":
    main()
