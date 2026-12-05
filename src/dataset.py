from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_transforms(train):
    if train:
        return T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

class CropDataset(Dataset):
    def __init__(self, root, split, classes=None):
        root = Path(root) / split
        self.classes = classes or sorted(p.name for p in root.iterdir() if p.is_dir())
        self.samples = [(p, i) for i, c in enumerate(self.classes)
                        for p in sorted((root / c).glob("*.jpg"))]
        self.tf = get_transforms(split == "train")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y