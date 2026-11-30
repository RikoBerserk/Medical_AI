import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import random_split

from flowlet.data.dataset_csv import BrainMRIDatasetCSV


def reconstruct_validation_split(
    csv_path,
    dataset_name,
    output_path,
    val_split=0.2,
    seed=42,
):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"{dataset_name}: CSV non trovato: {csv_path}"
        )

    print("=" * 70)
    print(f"DATASET: {dataset_name}")
    print("=" * 70)
    print(f"CSV: {csv_path}")

    # ------------------------------------------------------------
    # Carica lo stesso dataset utilizzato da FlowLet
    # ------------------------------------------------------------

    dataset = BrainMRIDatasetCSV(
        metadata_path=str(csv_path),
        transform=None,
        model_input_size=(112, 112, 112),
        filepath_col="FilePath",
        subject_id_col="SubjectID",
        condition_cols=["Age"],
        filter_col=None,
        filter_value=None,
    )

    # CSV originale
    df = pd.read_csv(csv_path)

    print(f"Righe CSV:              {len(df)}")
    print(f"Elementi FlowLet:       {len(dataset)}")

    # ------------------------------------------------------------
    # Controllo fondamentale
    # ------------------------------------------------------------

    if len(df) != len(dataset):
        raise RuntimeError(
            f"{dataset_name}: il CSV contiene {len(df)} righe ma "
            f"BrainMRIDatasetCSV contiene {len(dataset)} elementi.\n"
            "Non è sicuro usare direttamente gli indici del CSV."
        )

    # ------------------------------------------------------------
    # Stessa logica presente in scripts/train.py
    # ------------------------------------------------------------

    val_split = max(
        0.0,
        min(1.0, val_split)
    )

    train_size = int(
        (1.0 - val_split) * len(dataset)
    )

    val_size = (
        len(dataset) - train_size
    )

    print(f"Train size ricostruito: {train_size}")
    print(f"Val size ricostruito:   {val_size}")
    print(f"Seed:                    {seed}")

    generator = (
        torch.Generator()
        .manual_seed(seed)
    )

    train_subset, val_subset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )

    # ------------------------------------------------------------
    # Gli indici di random_split fanno riferimento al dataset
    # originale e quindi, dopo il controllo sopra, alle righe CSV.
    # ------------------------------------------------------------

    val_indices = list(
        val_subset.indices
    )

    val_df = (
        df.iloc[val_indices]
        .copy()
        .reset_index(drop=True)
    )

    # Informazioni aggiuntive utili per le metriche
    val_df.insert(
        0,
        "ValidationIndex",
        val_indices
    )

    val_df.insert(
        1,
        "ValidationSource",
        dataset_name
    )

    # ------------------------------------------------------------
    # Verifica FilePath
    # ------------------------------------------------------------

    if "FilePath" not in val_df.columns:
        raise RuntimeError(
            f"{dataset_name}: colonna FilePath non trovata."
        )

    existing_files = val_df[
        "FilePath"
    ].apply(
        lambda x: Path(str(x)).is_file()
    )

    missing = (
        ~existing_files
    ).sum()

    print(
        f"File MRI esistenti:      "
        f"{existing_files.sum()}/{len(val_df)}"
    )

    if missing > 0:
        print(
            f"ATTENZIONE: {missing} FilePath "
            "non esistono sul disco."
        )

    # ------------------------------------------------------------
    # Salvataggio
    # ------------------------------------------------------------

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    val_df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Validation CSV salvato:\n"
        f"{output_path}"
    )

    if "Age" in val_df.columns:
        print(
            f"Age min/max:             "
            f"{val_df['Age'].min()} / "
            f"{val_df['Age'].max()}"
        )

    if "SubjectID" in val_df.columns:
        print(
            f"Soggetti distinti:       "
            f"{val_df['SubjectID'].nunique()}"
        )

    print()

    return val_df


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Ricostruisce esattamente i validation split "
            "FlowLet con random_split e seed fisso."
        )
    )

    parser.add_argument(
        "--adni_csv",
        default=(
            "/mnt/data/Palmisano/datasets/"
            "main_dataset_catalog_final_preprocessed.csv"
        ),
    )

    parser.add_argument(
        "--openneuro_csv",
        default=(
            "/mnt/data/Palmisano/datasets/"
            "OpenNeuro_T1/metadata/"
            "openneuro_catalog_preprocessed.csv"
        ),
    )

    parser.add_argument(
        "--output_dir",
        default=(
            "/mnt/data/Palmisano/Medical_AI/"
            "results/quality_metrics/reference_sets"
        ),
    )

    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # ============================================================
    # ADNI
    # ============================================================

    adni_val = reconstruct_validation_split(
        csv_path=args.adni_csv,
        dataset_name="ADNI",
        output_path=(
            output_dir
            / "adni_validation.csv"
        ),
        val_split=args.val_split,
        seed=args.seed,
    )

    # ============================================================
    # OPENNEURO
    # ============================================================

    openneuro_val = reconstruct_validation_split(
        csv_path=args.openneuro_csv,
        dataset_name="OpenNeuro",
        output_path=(
            output_dir
            / "openneuro_validation.csv"
        ),
        val_split=args.val_split,
        seed=args.seed,
    )

    # ============================================================
    # COMBINED REFERENCE SET
    # ============================================================

    combined = pd.concat(
        [
            adni_val,
            openneuro_val,
        ],
        ignore_index=True,
        sort=False,
    )

    combined_path = (
        output_dir
        / "real_validation_combined.csv"
    )

    combined.to_csv(
        combined_path,
        index=False
    )

    print("=" * 70)
    print("VALIDATION REFERENCE SET")
    print("=" * 70)

    print(
        f"ADNI validation:         "
        f"{len(adni_val)}"
    )

    print(
        f"OpenNeuro validation:    "
        f"{len(openneuro_val)}"
    )

    print(
        f"Totale MRI reali:        "
        f"{len(combined)}"
    )

    print(
        f"CSV combinato:\n"
        f"{combined_path}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
