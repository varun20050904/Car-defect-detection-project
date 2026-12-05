import json, random
from pathlib import Path
import cv2

RAW = Path("data/raw")
OUT = Path("data/crops")
MARGIN, MIN_SIZE, SEED = 0.12, 40, 42
KEEP = {"dent", "scratch", "crack", "tire_flat", "glass_shatter", "lamp_broken"}
random.seed(SEED)

def overlaps(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)

for split in ["train", "valid", "test"]:
    folder = RAW / split
    coco = json.load(open(folder / "_annotations.coco.json"))
    cats = {c["id"]: c["name"].strip().lower().replace(" ", "_") for c in coco["categories"]}
    print(split, "categories:", sorted(cats.values()))
    imgs = {i["id"]: i for i in coco["images"]}
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    sizes, n_def = [], 0
    for img_id, anns in by_img.items():
        im = cv2.imread(str(folder / imgs[img_id]["file_name"]))
        if im is None:
            continue
        H, W = im.shape[:2]
        for a in anns:
            x, y, w, h = a["bbox"]
            sizes.append((w, h))
            name = cats[a["category_id"]]
            if name not in KEEP or w < MIN_SIZE or h < MIN_SIZE:
                continue
            mx, my = w * MARGIN, h * MARGIN
            x1, y1 = int(max(0, x - mx)), int(max(0, y - my))
            x2, y2 = int(min(W, x + w + mx)), int(min(H, y + h + my))
            d = OUT / split / name
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{img_id}_{a['id']}.jpg"), im[y1:y2, x1:x2])
            n_def += 1

    target = n_def // len(KEEP)
    made = 0
    ids = list(imgs.keys()); random.shuffle(ids)
    for img_id in ids:
        if made >= target or not sizes:
            break
        im = cv2.imread(str(folder / imgs[img_id]["file_name"]))
        if im is None:
            continue
        H, W = im.shape[:2]
        boxes = [a["bbox"] for a in by_img.get(img_id, [])]
        for _ in range(20):
            w, h = random.choice(sizes)
            w, h = int(w), int(h)
            if w < MIN_SIZE or h < MIN_SIZE or w >= W or h >= H:
                continue
            x, y = random.randint(0, W - w), random.randint(0, H - h)
            if any(overlaps((x, y, w, h), b) for b in boxes):
                continue
            d = OUT / split / "no_damage"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{img_id}_bg.jpg"), im[y:y + h, x:x + w])
            made += 1
            break

    print(split, "defect crops:", n_def, "| no_damage:", made)