from pathlib import Path
import nibabel as nib
import numpy as np
from collections import Counter

DATASET = Path("/mnt/data/home-ubuntu/work/Palmisano/datasets/HC")

files = sorted(list(DATASET.rglob("*.nii")) + list(DATASET.rglob("*.nii.gz")))

print(f"Numero MRI: {len(files)}")
print()

shapes = Counter()
spacings = Counter()
dtypes = Counter()

for i, f in enumerate(files):
    try:
        img = nib.load(f)

        shape = img.shape
        spacing = tuple(round(float(x), 3) for x in img.header.get_zooms()[:3])
        dtype = str(img.get_data_dtype())

        shapes[shape] += 1
        spacings[spacing] += 1
        dtypes[dtype] += 1

        # Analizziamo intensità di alcune MRI
        if i < 5:
            data = img.get_fdata()

            print(f"--- {f.name} ---")
            print("Shape:", shape)
            print("Spacing:", spacing)
            print("Datatype:", dtype)
            print("Min:", np.min(data))
            print("Max:", np.max(data))
            print("Mean:", np.mean(data))
            print("Std:", np.std(data))
            print("NaN:", np.isnan(data).sum())
            print("Inf:", np.isinf(data).sum())
            print("Voxel = 0:", np.mean(data == 0) * 100, "%")
            print()

    except Exception as e:
        print(f"ERRORE {f}: {e}")

print("\n===== RIEPILOGO DATASET =====")

print("\nSHAPE:")
for value, count in shapes.items():
    print(value, "->", count)

print("\nVOXEL SPACING:")
for value, count in spacings.items():
    print(value, "->", count)

print("\nDATATYPE:")
for value, count in dtypes.items():
    print(value, "->", count)
