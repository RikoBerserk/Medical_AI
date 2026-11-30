#!/usr/bin/env python3

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


# ============================================================
# DEFAULT PATHS
# ============================================================

DEFAULT_INPUT_CSV = (
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/"
    "metadata/openneuro_catalog.csv"
)

DEFAULT_OUTPUT_ROOT = (
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/"
    "preprocessed"
)

DEFAULT_OUTPUT_CSV = (
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/"
    "metadata/openneuro_catalog_preprocessed.csv"
)

DEFAULT_FSLDIR = "/mnt/data/Palmisano/tools/fsl"

EXPECTED_SHAPE = (91, 109, 91)


# ============================================================
# HELPERS
# ============================================================

def run_command(command, env=None):
    """
    Esegue un comando esterno e interrompe la singola scansione
    se il comando fallisce.
    """

    print()
    print("$", " ".join(str(x) for x in command))

    subprocess.run(
        [str(x) for x in command],
        check=True,
        env=env,
    )


def find_executable(name, extra_candidates=None):
    """
    Cerca prima nel PATH e poi in eventuali percorsi noti.
    """

    executable = shutil.which(name)

    if executable:
        return executable

    if extra_candidates:
        for candidate in extra_candidates:
            candidate = Path(candidate)

            if candidate.exists() and os.access(candidate, os.X_OK):
                return str(candidate)

    return None


def nifti_stem(path):
    """
    Rimuove correttamente .nii oppure .nii.gz.
    """

    name = Path(path).name

    if name.endswith(".nii.gz"):
        return name[:-7]

    if name.endswith(".nii"):
        return name[:-4]

    return Path(path).stem


def sanitize_name(value):
    """
    Rende una stringa sicura per usarla come nome cartella.
    """

    value = str(value)

    for char in [
        "/",
        "\\",
        " ",
        ":",
        ";",
        ",",
    ]:
        value = value.replace(char, "_")

    return value


def validate_output(path):
    """
    Controlla che il file finale esista, sia leggibile,
    abbia shape corretta e valori finiti.
    """

    path = Path(path)

    if not path.exists():
        return False

    try:
        img = nib.load(str(path))
        data = img.get_fdata(dtype=np.float32)

        if data.shape != EXPECTED_SHAPE:
            return False

        if not np.isfinite(data).all():
            return False

        nonzero = data[data != 0]

        if len(nonzero) == 0:
            return False

        return True

    except Exception:
        return False


# ============================================================
# Z-SCORE
# ============================================================

def apply_zscore(input_path, output_path):
    """
    Z-score esclusivamente sui voxel non-zero del cervello.
    I voxel di background rimangono a zero.
    """

    img = nib.load(str(input_path))

    data = img.get_fdata(
        dtype=np.float32
    )

    if data.shape != EXPECTED_SHAPE:
        raise RuntimeError(
            f"Shape inattesa dopo registrazione/BET: "
            f"{data.shape}, attesa {EXPECTED_SHAPE}"
        )

    mask = data != 0

    brain_values = data[mask]

    if brain_values.size == 0:
        raise RuntimeError(
            "La maschera cerebrale è vuota."
        )

    mean = float(
        brain_values.mean()
    )

    std = float(
        brain_values.std()
    )

    if std <= 1e-8:
        raise RuntimeError(
            f"Deviazione standard non valida: {std}"
        )

    normalized = np.zeros(
        data.shape,
        dtype=np.float32,
    )

    normalized[mask] = (
        brain_values - mean
    ) / std

    output_img = nib.Nifti1Image(
        normalized,
        img.affine,
        img.header,
    )

    output_img.set_data_dtype(
        np.float32
    )

    nib.save(
        output_img,
        str(output_path),
    )

    # Controllo finale
    saved = nib.load(
        str(output_path)
    ).get_fdata(
        dtype=np.float32
    )

    saved_nonzero = saved[saved != 0]

    print(
        f"Final shape: {saved.shape}"
    )

    print(
        f"Final brain mean: "
        f"{saved_nonzero.mean():.6f}"
    )

    print(
        f"Final brain std: "
        f"{saved_nonzero.std():.6f}"
    )


# ============================================================
# PREPROCESS SINGLE MRI
# ============================================================

def preprocess_single(
    input_path,
    output_dir,
    n4_bin,
    flirt_bin,
    bet_bin,
    mni_template,
    fsl_env,
    overwrite=False,
    keep_intermediates=False,
):

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_output = (
        output_dir
        / "brain_zscore.nii.gz"
    )

    if (
        not overwrite
        and validate_output(final_output)
    ):
        print(
            f"SKIP: output già valido: "
            f"{final_output}"
        )

        return final_output

    # --------------------------------------------------------
    # Intermediate paths
    # --------------------------------------------------------

    n4_output = (
        output_dir
        / "01_n4.nii.gz"
    )

    registered_output = (
        output_dir
        / "02_mni_registered.nii.gz"
    )

    affine_matrix = (
        output_dir
        / "02_mni_affine.mat"
    )

    brain_prefix = (
        output_dir
        / "03_brain"
    )

    brain_output = Path(
        str(brain_prefix)
        + ".nii.gz"
    )

    # --------------------------------------------------------
    # 1. N4 Bias Field Correction
    # --------------------------------------------------------

    run_command(
        [
            n4_bin,
            "-d",
            "3",
            "-i",
            input_path,
            "-o",
            n4_output,
        ]
    )

    # --------------------------------------------------------
    # 2. FLIRT -> MNI152 2mm
    # --------------------------------------------------------

    run_command(
        [
            flirt_bin,
            "-in",
            n4_output,
            "-ref",
            mni_template,
            "-out",
            registered_output,
            "-omat",
            affine_matrix,
            "-dof",
            "12",
            "-interp",
            "trilinear",
        ],
        env=fsl_env,
    )

    # --------------------------------------------------------
    # 3. BET skull stripping
    # --------------------------------------------------------

    run_command(
        [
            bet_bin,
            registered_output,
            brain_prefix,
            "-R",
            "-f",
            "0.5",
            "-g",
            "0",
        ],
        env=fsl_env,
    )

    if not brain_output.exists():
        raise RuntimeError(
            f"BET non ha prodotto: "
            f"{brain_output}"
        )

    # --------------------------------------------------------
    # 4. Z-score
    # --------------------------------------------------------

    apply_zscore(
        brain_output,
        final_output,
    )

    if not validate_output(
        final_output
    ):
        raise RuntimeError(
            "Il file finale non supera "
            "la validazione."
        )

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    if not keep_intermediates:

        for tmp in [
            n4_output,
            registered_output,
            affine_matrix,
            brain_output,
            Path(
                str(brain_prefix)
                + "_mask.nii.gz"
            ),
        ]:
            try:
                if tmp.exists():
                    tmp.unlink()

            except Exception as exc:
                print(
                    f"WARNING cleanup {tmp}: "
                    f"{exc}"
                )

    return final_output


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Preprocessing OpenNeuro T1 "
            "per FlowLet."
        )
    )

    parser.add_argument(
        "--input_csv",
        default=DEFAULT_INPUT_CSV,
    )

    parser.add_argument(
        "--output_root",
        default=DEFAULT_OUTPUT_ROOT,
    )

    parser.add_argument(
        "--output_csv",
        default=DEFAULT_OUTPUT_CSV,
    )

    parser.add_argument(
        "--fsldir",
        default=DEFAULT_FSLDIR,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Processa solo le prime N MRI. "
            "Utile per smoke test."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Rigenera anche gli output "
            "già presenti."
        ),
    )

    parser.add_argument(
        "--keep_intermediates",
        action="store_true",
        help=(
            "Mantiene N4, registrazione "
            "e BET intermedi."
        ),
    )

    args = parser.parse_args()

    input_csv = Path(
        args.input_csv
    )

    output_root = Path(
        args.output_root
    )

    output_csv = Path(
        args.output_csv
    )

    fsldir = Path(
        args.fsldir
    )

    # ========================================================
    # CHECK INPUT
    # ========================================================

    if not input_csv.exists():
        raise FileNotFoundError(
            f"Catalogo non trovato: "
            f"{input_csv}"
        )

    df = pd.read_csv(
        input_csv
    )

    required_columns = [
        "FilePath",
        "SubjectID",
        "Age",
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonne mancanti nel CSV: "
            + ", ".join(missing_columns)
        )

    if args.limit is not None:
        df = df.head(
            args.limit
        ).copy()

    # ========================================================
    # SOFTWARE
    # ========================================================

    flirt_bin = find_executable(
        "flirt",
        [
            fsldir / "bin" / "flirt",
            fsldir / "share" / "fsl" / "bin" / "flirt",
        ],
    )

    bet_bin = find_executable(
        "bet",
        [
            fsldir / "bin" / "bet",
            fsldir / "share" / "fsl" / "bin" / "bet",
        ],
    )

    n4_bin = find_executable(
        "N4BiasFieldCorrection"
    )

    if not flirt_bin:
        raise RuntimeError(
            "FLIRT non trovato."
        )

    if not bet_bin:
        raise RuntimeError(
            "BET non trovato."
        )

    if not n4_bin:
        raise RuntimeError(
            "N4BiasFieldCorrection non trovato "
            "nel PATH. Aggiungi ANTs al PATH "
            "prima di eseguire lo script."
        )

    mni_template = (
        fsldir
        / "data"
        / "standard"
        / "MNI152_T1_2mm.nii.gz"
    )

    if not mni_template.exists():
        raise FileNotFoundError(
            f"Template MNI non trovato: "
            f"{mni_template}"
        )

    # ========================================================
    # FSL ENV
    # ========================================================

    fsl_env = os.environ.copy()

    fsl_env["FSLDIR"] = str(
        fsldir
    )

    fsl_env["FSLOUTPUTTYPE"] = (
        "NIFTI_GZ"
    )

    current_path = (
        fsl_env.get(
            "PATH",
            "",
        )
    )

    fsl_env["PATH"] = (
        f"{fsldir / 'bin'}:"
        f"{fsldir / 'share' / 'fsl' / 'bin'}:"
        f"{current_path}"
    )

    # ========================================================
    # INFO
    # ========================================================

    print("=" * 70)
    print("OPENNEURO -> FLOWLET PREPROCESSING")
    print("=" * 70)

    print(
        f"Input catalog:  {input_csv}"
    )

    print(
        f"MRI to process: {len(df)}"
    )

    print(
        f"Output root:    {output_root}"
    )

    print(
        f"N4:             {n4_bin}"
    )

    print(
        f"FLIRT:          {flirt_bin}"
    )

    print(
        f"BET:            {bet_bin}"
    )

    print(
        f"MNI template:   {mni_template}"
    )

    print("=" * 70)

    # ========================================================
    # PROCESS
    # ========================================================

    successful_rows = []
    failures = []

    total = len(df)

    for index, row in df.iterrows():

        input_path = Path(
            str(row["FilePath"])
        )

        subject_id = sanitize_name(
            row["SubjectID"]
        )

        scan_name = sanitize_name(
            nifti_stem(input_path)
        )

        # Evita collisioni se uno stesso soggetto
        # dovesse avere più T1/sessioni.
        scan_dir_name = (
            f"{subject_id}__{scan_name}"
        )

        output_dir = (
            output_root
            / scan_dir_name
        )

        print()
        print("=" * 70)
        print(
            f"[{len(successful_rows) + len(failures) + 1}/{total}] "
            f"{row['SubjectID']}"
        )
        print("=" * 70)

        print(
            f"Input: {input_path}"
        )

        if not input_path.exists():

            error = (
                f"Input file not found: "
                f"{input_path}"
            )

            print(
                f"ERROR: {error}"
            )

            failures.append(
                {
                    "SubjectID": row[
                        "SubjectID"
                    ],
                    "FilePath": str(
                        input_path
                    ),
                    "Error": error,
                }
            )

            continue

        try:

            final_output = preprocess_single(
                input_path=input_path,
                output_dir=output_dir,
                n4_bin=n4_bin,
                flirt_bin=flirt_bin,
                bet_bin=bet_bin,
                mni_template=mni_template,
                fsl_env=fsl_env,
                overwrite=args.overwrite,
                keep_intermediates=args.keep_intermediates,
            )

            new_row = row.to_dict()

            new_row[
                "OriginalFilePath"
            ] = str(
                input_path.resolve()
            )

            new_row[
                "FilePath"
            ] = str(
                final_output.resolve()
            )

            new_row[
                "Preprocessing"
            ] = (
                "N4+FLIRT_MNI152_2mm+"
                "BET+zscore"
            )

            successful_rows.append(
                new_row
            )

            print(
                f"SUCCESS: {final_output}"
            )

        except Exception as exc:

            print(
                f"ERROR processing "
                f"{row['SubjectID']}: "
                f"{exc}"
            )

            failures.append(
                {
                    "SubjectID": row[
                        "SubjectID"
                    ],
                    "FilePath": str(
                        input_path
                    ),
                    "Error": str(
                        exc
                    ),
                }
            )

    # ========================================================
    # SAVE CATALOG
    # ========================================================

    successful_df = pd.DataFrame(
        successful_rows
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    successful_df.to_csv(
        output_csv,
        index=False,
    )

    # ========================================================
    # FAILURES CSV
    # ========================================================

    failures_path = (
        output_csv.parent
        / "openneuro_preprocessing_failures.csv"
    )

    if failures:

        pd.DataFrame(
            failures
        ).to_csv(
            failures_path,
            index=False,
        )

    elif failures_path.exists():

        failures_path.unlink()

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)

    print(
        f"Requested:  {total}"
    )

    print(
        f"Successful: {len(successful_rows)}"
    )

    print(
        f"Failed:     {len(failures)}"
    )

    print()
    print(
        f"Output catalog:\n"
        f"{output_csv}"
    )

    if failures:

        print()
        print(
            f"Failures catalog:\n"
            f"{failures_path}"
        )

    print("=" * 70)

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
