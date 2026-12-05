from pathlib import Path
for split in ["train", "valid", "test"]:
    print(split)
    for c in sorted(Path("data/crops", split).iterdir()):
        print("  ", c.name, len(list(c.glob("*.jpg"))))