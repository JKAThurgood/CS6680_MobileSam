from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
from PIL import Image
from mobile_sam import sam_model_registry, SamPredictor
from benchmark_metrics import segmentation_metrics

# Change these to select a saved trial.
RESULTS_DIR = Path("placement_metrics")
IMAGE_NAME = "Maine_Coon_42"
CLICK_COUNT = 5
CONDITION = "well_placed"
SEED = 0

DATA_DIR = Path("data/oxford-iiit-pet")
CHECKPOINT = Path("weights/mobile_sam.pt")

# Load the exact click coordinates used in the saved trial.
with (RESULTS_DIR / "results.csv").open(newline="") as f:
    row = next(
        (
            r for r in csv.DictReader(f)
            if r["image"] == IMAGE_NAME
            and int(r["click_count"]) == CLICK_COUNT
            and r["condition"] == CONDITION
            and int(r["seed"]) == SEED
        ),
        None,
    )

if row is None:
    raise ValueError("Trial not found. Check the image, count, condition, and seed.")

image = np.array(
    Image.open(DATA_DIR / "images" / f"{IMAGE_NAME}.jpg").convert("RGB")
)
annotation = np.array(
    Image.open(DATA_DIR / "annotations" / "trimaps" / f"{IMAGE_NAME}.png")
)
points = np.array(json.loads(row["points_xy"]), dtype=np.float32)

# Run the same model and select its highest-confidence mask.
model = sam_model_registry["vit_t"](checkpoint=str(CHECKPOINT))
model.to("cpu").eval()
predictor = SamPredictor(model)

with torch.inference_mode():
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=np.ones(len(points), dtype=int),
        multimask_output=True,
    )

predicted = masks[np.argmax(scores)].astype(bool)
reference = annotation == 1


# Use the same contour definition as benchmark_metrics.py.
def contour(mask):
    mask = mask.astype(np.uint8)
    eroded = cv2.erode(
        mask,
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (mask != 0) & (eroded == 0)


reference_edge = contour(reference)
predicted_edge = contour(predicted)

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

# Show the annotation's uncertain boundary band.
band_view = image.copy()
band = annotation == 3
band_view[band] = (
    0.4 * band_view[band] + 0.6 * np.array([255, 255, 0])
).astype(np.uint8)

axes[0].imshow(band_view)
axes[0].set_title("Oxford annotation: uncertain boundary in yellow")

# Draw contours without enlarging them.
overlay = image.copy()
overlay[reference_edge] = [0, 255, 255]
overlay[predicted_edge] = [255, 0, 255]
overlay[reference_edge & predicted_edge] = [255, 255, 255]

axes[1].imshow(overlay)
axes[1].scatter(
    points[:, 0], points[:, 1],
    c="red", edgecolors="white", s=35,
)
axes[1].set_title(
    "Reference: cyan | Prediction: magenta\n"
    "Exact overlap: white | Clicks: red"
)

for ax in axes:
    ax.axis("off")

fig.suptitle(f"{IMAGE_NAME}: {CLICK_COUNT} clicks, {CONDITION}, seed {SEED}")
fig.tight_layout()
plt.show()

# Check how much the boundary score changes with tolerance.
for tolerance in [2, 5, 10]:
    metrics = segmentation_metrics(predicted, annotation, tolerance)
    print(
        f"Tolerance {tolerance:2d} px: "
        f"Boundary F-score = {metrics['boundary_f_score']:.4f}"
    )