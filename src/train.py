import json, torch, torch.nn as nn, numpy as np
from torch.utils.data import DataLoader
from torchvision import models
from sklearn.metrics import f1_score
from dataset import CropDataset

def run_stage(model, tr, va, epochs, lr, params, ckpt, crit, dev):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    best = 0.0
    for ep in range(epochs):
        model.train(); tl = 0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tl += loss.item() * len(y)
        model.eval(); yt, yp, vl = [], [], 0
        with torch.no_grad():
            for x, y in va:
                out = model(x.to(dev))
                vl += crit(out, y.to(dev)).item() * len(y)
                yp += out.argmax(1).cpu().tolist(); yt += y.tolist()
        f1 = f1_score(yt, yp, average="macro")
        acc = float(np.mean(np.array(yt) == np.array(yp)))
        sched.step(f1)
        print(f"ep{ep+1} train_loss {tl/len(tr.dataset):.3f} val_loss {vl/len(va.dataset):.3f} "
              f"val_acc {acc:.3f} val_macroF1 {f1:.3f}")
        if f1 > best:
            best = f1; torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt))
    return best

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    train_ds = CropDataset("data/crops", "train")
    classes = train_ds.classes
    val_ds = CropDataset("data/crops", "valid", classes)
    tr = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
    va = DataLoader(val_ds, batch_size=32, num_workers=2)
    json.dump(classes, open("results/classes.json", "w"))

    counts = np.bincount([y for _, y in train_ds.samples], minlength=len(classes))
    w = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float).to(dev)
    crit = nn.CrossEntropyLoss(weight=w)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(dev)

    for p in model.parameters(): p.requires_grad = False
    for p in model.fc.parameters(): p.requires_grad = True
    print("Stage 1 (frozen backbone)")
    b1 = run_stage(model, tr, va, 5, 1e-3, model.fc.parameters(), "results/baseline.pt", crit, dev)

    for p in model.parameters(): p.requires_grad = True
    print("Stage 2 (fine-tune all)")
    b2 = run_stage(model, tr, va, 12, 1e-4, model.parameters(), "results/best.pt", crit, dev)
    print(f"best val macro F1: baseline {b1:.3f} | fine-tuned {b2:.3f}")

if __name__ == "__main__":
    main()