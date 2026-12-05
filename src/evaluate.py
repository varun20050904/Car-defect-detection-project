import json, torch, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import models
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from dataset import CropDataset
from PIL import Image

def load(path, n, dev):
    m = models.resnet18(); m.fc = nn.Linear(m.fc.in_features, n)
    m.load_state_dict(torch.load(path, map_location=dev)); return m.to(dev).eval()

def predict(m, dl, dev):
    yt, yp = [], []
    with torch.no_grad():
        for x, y in dl:
            yp += m(x.to(dev)).argmax(1).cpu().tolist(); yt += y.tolist()
    return np.array(yt), np.array(yp)

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    classes = json.load(open("results/classes.json"))
    ds = CropDataset("data/crops", "test", classes)
    dl = DataLoader(ds, batch_size=32, num_workers=2)
    lines = []

    for name in ["baseline", "best"]:
        yt, yp = predict(load(f"results/{name}.pt", len(classes), dev), dl, dev)
        rep = classification_report(yt, yp, labels=range(len(classes)),
                                    target_names=classes, digits=3)
        lines.append(f"== {name} ==\n{rep}\nmacro F1: {f1_score(yt, yp, average='macro'):.3f}\n")
        if name == "best":
            cm = confusion_matrix(yt, yp, labels=range(len(classes)))
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
            ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, cm[i, j], ha="center", va="center")
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150); plt.close()

            wrong = [i for i in range(len(yt)) if yt[i] != yp[i]][:30]
            if wrong:
                cols = 6; rows = (len(wrong) + cols - 1) // cols
                fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.8), squeeze=False)
                for a in axs.flat: a.axis("off")
                for a, i in zip(axs.flat, wrong):
                    a.imshow(Image.open(ds.samples[i][0]).convert("RGB"))
                    a.set_title(f"T:{classes[yt[i]]}\nP:{classes[yp[i]]}", fontsize=8)
                plt.tight_layout(); plt.savefig("results/wrong_predictions.png", dpi=150); plt.close()

    open("results/metrics.txt", "w").write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    main()