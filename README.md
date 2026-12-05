# Car Defect Classifier

A ResNet18 classifier that identifies the type of damage in a cropped photo of a car: crack, dent, glass shatter, broken lamp, flat tyre, scratch, or no damage. Built as a prototype for used-car inspection, where automatically labelling defects can speed up condition reports.

## Dataset

- **Source:** CarDD (re-upload on Roboflow Universe, 2,850 images, 6 defect classes): https://universe.roboflow.com/acxiomkmc-hjkie/cardd-zemgu
- **Classes built:** each annotated bounding box was cropped (12% margin, crops under 40 px dropped) and saved by class. A `no_damage` class was built from random background patches of similar size that do not overlap any annotated box.
- **Split:** the dataset's own train/valid/test split, which is by image, so crops from the same photo never appear in different splits (no leakage).

| Split | Crops |
|---|---|
| Train | 4,632 |
| Valid | 1,460 |
| Test | 445 |

## Method

- **Model:** ResNet18 pretrained on ImageNet, final layer replaced for 7 classes.
- **Preprocessing:** resize to 224x224, ImageNet normalisation.
- **Augmentation (train only):** random resized crop, horizontal flip, rotation up to 10 degrees, brightness/contrast jitter.
- **Training:** stage 1 trains only the final layer for 5 epochs (this is the baseline); stage 2 fine-tunes the whole network for 12 epochs at lr 1e-4. Adam, ReduceLROnPlateau, class-weighted cross-entropy for imbalance. The checkpoint with the best validation macro F1 is kept.

## Results (test set)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| crack | 0.679 | 0.864 | 0.760 | 22 |
| dent | 0.785 | 0.802 | 0.793 | 91 |
| glass_shatter | 1.000 | 1.000 | 1.000 | 38 |
| lamp_broken | 0.900 | 0.947 | 0.923 | 38 |
| no_damage | 0.946 | 0.841 | 0.891 | 63 |
| scratch | 0.899 | 0.869 | 0.884 | 175 |
| tire_flat | 0.857 | 1.000 | 0.923 | 18 |
| **Macro avg** | 0.867 | 0.903 | **0.882** | 445 |

Accuracy: 0.874.

| Model | Test macro F1 |
|---|---|
| ResNet18, frozen backbone (baseline) | 0.710 |
| ResNet18, fine-tuned | **0.882** |

![Confusion matrix](results/confusion_matrix.png)

## Error analysis

![Wrong predictions](results/wrong_predictions.png)

Most of the 56 test errors are between dent and scratch (26), and scratch is also sometimes predicted as crack. Many failing crops contain more than one damage type (for example a dent with scratches), so the single-label setup is ambiguous. Some no_damage crops are random background patches that include panel seams, headlamps or unlabelled damage. Very thin or low-resolution crops are also hard, since resizing to 224x224 distorts them. Crack (22) and tire_flat (18) have small test sets, so their scores are noisy.

**Next steps:** a detection model (such as YOLO) that handles several defects per photo, a cleaner no_damage class, and padding crops to square instead of stretching them.

## Limitations

- The model classifies crops, not full photos. It needs a defect location as input.
- Trained on one dataset, so it may not generalise to other cameras, lighting or car types.

## How to run

```bash
pip install -r requirements.txt
# download the dataset from the link above (COCO format) into data/raw/{train,valid,test}
python src/prepare_data.py     # builds data/crops
python src/train.py            # trains, saves results/best.pt
python src/evaluate.py         # test-set metrics and plots
python src/predict.py path/to/crop.jpg
```

## Dataset credit

CarDD, re-uploaded on Roboflow Universe by Acxiomkmc (CC BY 4.0). 
