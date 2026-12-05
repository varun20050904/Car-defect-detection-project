import sys, json, torch, torch.nn as nn
from PIL import Image
from torchvision import models
from dataset import get_transforms

classes = json.load(open("results/classes.json"))
m = models.resnet18(); m.fc = nn.Linear(m.fc.in_features, len(classes))
m.load_state_dict(torch.load("results/best.pt", map_location="cpu")); m.eval()
x = get_transforms(False)(Image.open(sys.argv[1]).convert("RGB")).unsqueeze(0)
p = torch.softmax(m(x), 1)[0]
print(f"{classes[p.argmax()]}  ({p.max():.1%})")