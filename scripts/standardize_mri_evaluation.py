import os
import glob
import json
import shutil
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

TARGET_SHAPE = (181, 217, 181)
TARGET_SPACING = (1.0, 1.0, 1.0)

ROOT = "/home/ubuntu/work/Palmisano/Medical_AI"

OUT_ROOT = os.path.join(
    ROOT,
    "results/eval_standardized_181x217x181"
)

FLOWLET_DIR = os.path.join(
    ROOT,
    "external/FlowLet/generated_samples/thesis_202_ode30_4gpu"
)

MAISI_PRE_DIR = os.path.join(
    ROOT,
    "external/NV-Generate-CTMR/generated_samples/"
    "thesis_202_maisi_pretrained_steps30_4gpu"
)

MAISI_FT_DIR = os.path.join(
    ROOT,
    "external/NV-Generate-CTMR/generated_samples/"
    "thesis_202_maisi_finetuned_steps30_4gpu"
)

VAL_JSON = os.path.join(
    ROOT,
    "finetune_hc/validation_hc.json"
)

DATA_ROOT = "/home/ubuntu/work/Palmisano/datasets/HC"


def center_crop_or_pad(x, target_shape):
    out = x

    # center crop
    slices = []
    for size, target in zip(out.shape, target_shape):
        if size > target:
            start = (size - target) // 2
            slices.append(slice(start, start + target))
        else:
            slices.append(slice(None))

    out = out[tuple(slices)]

    # center pad
    pads = []
    for size, target in zip(out.shape, target_shape):
        if size < target:
            total = target - size
            before = total // 2
            after = total - before
            pads.append((before, after))
        else:
            pads.append((0, 0))

    if any(a or b for a, b in pads):
        out = np.pad(out, pads, mode="constant", constant_values=0)

    return out


def standardize_file(src, dst):
    img = nib.load(src)

    # Make orientation canonical/RAS
    img = nib.as_closest_canonical(img)

    data = img.get_fdata(dtype=np.float32)
    spacing = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)

    # Resample only when spacing differs from 1 mm.
    if not np.allclose(spacing, TARGET_SPACING, atol=1e-4):
        factors = spacing / np.asarray(TARGET_SPACING)

        data = zoom(
            data,
            zoom=factors,
            order=1,          # linear interpolation
            mode="constant",
            cval=0.0,
            prefilter=False
        )

    data = center_crop_or_pad(data, TARGET_SHAPE)

    if data.shape != TARGET_SHAPE:
        raise RuntimeError(
            f"Unexpected final shape {data.shape} for {src}"
        )

    # Standard evaluation geometry.
    affine = np.eye(4, dtype=np.float32)

    out_img = nib.Nifti1Image(
        data.astype(np.float32),
        affine=affine
    )

    out_img.header.set_zooms(TARGET_SPACING)

    nib.save(out_img, dst)


def collect_generated(root):
    return sorted(
        glob.glob(
            os.path.join(root, "**", "*.nii.gz"),
            recursive=True
        )
    )


def load_real_validation():
    with open(VAL_JSON) as f:
        d = json.load(f)

    if isinstance(d, list):
        items = d
    else:
        lists = [v for v in d.values() if isinstance(v, list)]
        items = max(lists, key=len)

    paths = []

    for item in items:
        if isinstance(item, str):
            p = item
        else:
            p = None
            for key in [
                "image",
                "image_path",
                "path",
                "filepath",
                "FilePath"
            ]:
                if key in item:
                    p = item[key]
                    break

        if p is None:
            raise RuntimeError(f"Path not found in: {item}")

        if not os.path.isabs(p):
            p = os.path.join(DATA_ROOT, p)

        paths.append(p)

    return paths


SETS = {
    "real": load_real_validation(),
    "flowlet": collect_generated(FLOWLET_DIR),
    "maisi_pretrained": collect_generated(MAISI_PRE_DIR),
    "maisi_finetuned": collect_generated(MAISI_FT_DIR),
}


for name, files in SETS.items():
    print(f"\n=== {name} ===")
    print("Found:", len(files))

    if len(files) != 202:
        raise RuntimeError(
            f"{name}: expected 202 MRI, found {len(files)}"
        )

    out_dir = os.path.join(OUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)

    for i, src in enumerate(files):
        dst = os.path.join(
            out_dir,
            f"{name}_{i:03d}.nii.gz"
        )

        standardize_file(src, dst)

        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f"{i + 1}/{len(files)}")

print("\nDONE")
