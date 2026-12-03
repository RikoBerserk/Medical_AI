import argparse
import csv
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_msssim import ms_ssim


# ================================================================
# NIFTI UTILITIES
# ================================================================

def load_nifti(path):
    data = nib.load(str(path)).get_fdata().astype(np.float32)

    if data.ndim != 3:
        raise ValueError(
            f"{path}: expected a 3D MRI, got shape {data.shape}"
        )

    return data


def normalize_01(volume):
    """
    Normalizza ogni volume individualmente in [0, 1].
    """

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    vmin = float(np.min(volume))
    vmax = float(np.max(volume))

    if vmax <= vmin:
        return np.zeros_like(
            volume,
            dtype=np.float32,
        )

    volume = (
        volume - vmin
    ) / (
        vmax - vmin
    )

    return volume.astype(
        np.float32
    )


# ================================================================
# INPUT PATHS
# ================================================================

def load_real_paths(csv_path):
    """
    Legge TUTTI i FilePath presenti nel CSV validation combinato.
    """

    paths = []

    with open(
        csv_path,
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        if "FilePath" not in reader.fieldnames:
            raise ValueError(
                "CSV must contain a FilePath column."
            )

        for row in reader:

            path = Path(
                row["FilePath"]
            )

            if not path.is_file():
                raise FileNotFoundError(
                    f"Real MRI not found: {path}"
                )

            paths.append(path)

    return paths


def load_synthetic_paths(directory):

    directory = Path(
        directory
    )

    paths = sorted(
        list(
            directory.glob("*.nii")
        )
        +
        list(
            directory.glob("*.nii.gz")
        )
    )

    if len(paths) == 0:
        raise RuntimeError(
            f"No NIfTI files found in {directory}"
        )

    return paths


# ================================================================
# COMMON REPRESENTATION FOR MMD
# ================================================================

def downsample_tensor(
    tensor,
    size=(32, 32, 32),
):

    return F.interpolate(
        tensor,
        size=size,
        mode="trilinear",
        align_corners=False,
    )


def prepare_feature_matrix(
    paths,
    device,
):

    features = []

    total = len(paths)

    for i, path in enumerate(
        paths,
        1,
    ):

        volume = normalize_01(
            load_nifti(path)
        )

        tensor = (
            torch
            .from_numpy(volume)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )

        tensor = downsample_tensor(
            tensor,
            size=(32, 32, 32),
        )

        feature = (
            tensor
            .flatten()
            .detach()
            .cpu()
        )

        features.append(
            feature
        )

        print(
            f"Feature {i}/{total}",
            end="\r",
        )

    print()

    return torch.stack(
        features
    )


# ================================================================
# MMD
# ================================================================

def rbf_mmd(
    real_features,
    synthetic_features,
):

    x = real_features
    y = synthetic_features

    combined = torch.cat(
        [x, y],
        dim=0,
    )

    pairwise_sq = (
        torch.cdist(
            combined,
            combined,
            p=2,
        )
        ** 2
    )

    mask = torch.triu(
        torch.ones_like(
            pairwise_sq,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    positive_distances = (
        pairwise_sq[mask]
    )

    positive_distances = (
        positive_distances[
            positive_distances > 0
        ]
    )

    if (
        positive_distances.numel()
        == 0
    ):

        median_distance = (
            torch.tensor(
                1.0,
                device=combined.device,
            )
        )

    else:

        median_distance = (
            torch.median(
                positive_distances
            )
        )

    gamma = (
        1.0
        /
        (
            2.0
            * median_distance
        )
    )

    k_xx = torch.exp(
        -gamma
        * (
            torch.cdist(
                x,
                x,
            )
            ** 2
        )
    )

    k_yy = torch.exp(
        -gamma
        * (
            torch.cdist(
                y,
                y,
            )
            ** 2
        )
    )

    k_xy = torch.exp(
        -gamma
        * (
            torch.cdist(
                x,
                y,
            )
            ** 2
        )
    )

    n = x.shape[0]
    m = y.shape[0]

    if n < 2 or m < 2:
        raise ValueError(
            "Need at least 2 real and 2 synthetic images for MMD."
        )

    term_xx = (
        k_xx.sum()
        - torch.diagonal(
            k_xx
        ).sum()
    ) / (
        n * (n - 1)
    )

    term_yy = (
        k_yy.sum()
        - torch.diagonal(
            k_yy
        ).sum()
    ) / (
        m * (m - 1)
    )

    term_xy = (
        2.0
        * k_xy.mean()
    )

    mmd = (
        term_xx
        + term_yy
        - term_xy
    )

    return float(
        mmd.item()
    )


# ================================================================
# MS-SSIM
# ================================================================

def compute_ms_ssim(
    paths,
    device,
    num_pairs,
    seed,
):

    if len(paths) < 2:
        raise ValueError(
            "At least two MRI are required."
        )

    rng = random.Random(
        seed
    )

    max_possible_pairs = (
        len(paths)
        * (
            len(paths) - 1
        )
        // 2
    )

    num_pairs = min(
        num_pairs,
        max_possible_pairs,
    )

    selected_pairs = set()

    while (
        len(selected_pairs)
        < num_pairs
    ):

        i, j = rng.sample(
            range(
                len(paths)
            ),
            2,
        )

        if i > j:
            i, j = j, i

        selected_pairs.add(
            (i, j)
        )

    values = []

    for idx, (
        i,
        j,
    ) in enumerate(
        selected_pairs,
        1,
    ):

        v1 = normalize_01(
            load_nifti(
                paths[i]
            )
        )

        v2 = normalize_01(
            load_nifti(
                paths[j]
            )
        )

        x = (
            torch
            .from_numpy(v1)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )

        y = (
            torch
            .from_numpy(v2)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device)
        )

        value = ms_ssim(
            x,
            y,
            data_range=1.0,
            size_average=True,
            win_size=5,
        )

        values.append(
            float(
                value.item()
            )
        )

        print(
            f"MS-SSIM pair "
            f"{idx}/{num_pairs}",
            end="\r",
        )

    print()

    return (
        float(
            np.mean(values)
        ),
        float(
            np.std(values)
        ),
        float(
            np.min(values)
        ),
        float(
            np.max(values)
        ),
    )


# ================================================================
# MAIN
# ================================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "MRI generative quality evaluation "
            "using MMD and intra-set MS-SSIM."
        )
    )

    parser.add_argument(
        "--real_csv",
        required=True,
        help=(
            "CSV containing validation MRI FilePath values."
        ),
    )

    parser.add_argument(
        "--synthetic_dir",
        required=True,
        help=(
            "Directory containing synthetic NIfTI MRI."
        ),
    )

    parser.add_argument(
        "--num_pairs",
        type=int,
        default=1000,
        help=(
            "Number of random pairs used for MS-SSIM."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=87,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("MRI QUALITY EVALUATION")
    print("=" * 70)

    print(
        f"Device:                     {device}"
    )

    # ------------------------------------------------------------
    # Load paths
    # ------------------------------------------------------------

    real_paths = load_real_paths(
        args.real_csv
    )

    synthetic_paths = (
        load_synthetic_paths(
            args.synthetic_dir
        )
    )

    print(
        f"Real validation MRI:        "
        f"{len(real_paths)}"
    )

    print(
        f"Synthetic MRI:              "
        f"{len(synthetic_paths)}"
    )

    print(
        f"MS-SSIM pairs:              "
        f"{args.num_pairs}"
    )

    print()

    # ============================================================
    # MMD
    # ============================================================

    print("=" * 70)
    print("PREPARING REAL FEATURES")
    print("=" * 70)

    real_features = (
        prepare_feature_matrix(
            real_paths,
            device,
        )
        .to(device)
    )

    print()

    print("=" * 70)
    print("PREPARING SYNTHETIC FEATURES")
    print("=" * 70)

    synthetic_features = (
        prepare_feature_matrix(
            synthetic_paths,
            device,
        )
        .to(device)
    )

    print()

    print("=" * 70)
    print("CALCULATING MMD")
    print("=" * 70)

    mmd = rbf_mmd(
        real_features,
        synthetic_features,
    )

    # ============================================================
    # SYNTHETIC MS-SSIM
    # ============================================================

    print()

    print("=" * 70)
    print("SYNTHETIC MS-SSIM")
    print("=" * 70)

    (
        synth_ms_mean,
        synth_ms_std,
        synth_ms_min,
        synth_ms_max,
    ) = compute_ms_ssim(
        synthetic_paths,
        device,
        args.num_pairs,
        args.seed,
    )

    # ============================================================
    # REAL MS-SSIM
    # ============================================================

    print()

    print("=" * 70)
    print("REAL VALIDATION MS-SSIM")
    print("=" * 70)

    (
        real_ms_mean,
        real_ms_std,
        real_ms_min,
        real_ms_max,
    ) = compute_ms_ssim(
        real_paths,
        device,
        args.num_pairs,
        args.seed,
    )

    # ============================================================
    # RESULTS
    # ============================================================

    print()

    print("=" * 70)
    print("QUALITY RESULTS")
    print("=" * 70)

    print(
        f"Real MRI:                    "
        f"{len(real_paths)}"
    )

    print(
        f"Synthetic MRI:               "
        f"{len(synthetic_paths)}"
    )

    print()

    print(
        f"MMD real vs synthetic:       "
        f"{mmd:.6f}"
    )

    print()

    print(
        "Synthetic MS-SSIM"
    )

    print(
        f"  Mean:                      "
        f"{synth_ms_mean:.6f}"
    )

    print(
        f"  Std:                       "
        f"{synth_ms_std:.6f}"
    )

    print(
        f"  Min:                       "
        f"{synth_ms_min:.6f}"
    )

    print(
        f"  Max:                       "
        f"{synth_ms_max:.6f}"
    )

    print()

    print(
        "Real validation MS-SSIM"
    )

    print(
        f"  Mean:                      "
        f"{real_ms_mean:.6f}"
    )

    print(
        f"  Std:                       "
        f"{real_ms_std:.6f}"
    )

    print(
        f"  Min:                       "
        f"{real_ms_min:.6f}"
    )

    print(
        f"  Max:                       "
        f"{real_ms_max:.6f}"
    )

    print()

    diversity_gap = (
        synth_ms_mean
        - real_ms_mean
    )

    print(
        f"MS-SSIM diversity gap:       "
        f"{diversity_gap:+.6f}"
    )

    print("=" * 70)

    print()

    print("Interpretation:")
    print(
        "- Lower MMD means the synthetic distribution "
        "is closer to the real validation distribution."
    )
    print(
        "- Higher intra-set MS-SSIM means images "
        "are more similar to each other."
    )
    print(
        "- Synthetic MS-SSIM close to real MS-SSIM "
        "suggests diversity closer to the real dataset."
    )


if __name__ == "__main__":
    main()
