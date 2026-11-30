#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

import pandas as pd


# ============================================================
# UTILITY
# ============================================================

def normalize_image_id(value):
    """
    Converte valori come:
        I40172
        40172
        40172.0
    in:
        I40172
    """

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.upper().startswith("I"):
        value = value[1:]

    if not value.isdigit():
        return None

    return f"I{value}"


def extract_image_id_from_path(path):
    """
    Cerca un Image ID ADNI all'interno del nome del file.

    Esempio:
    ADNI_136_S_0086_..._I40172.nii
    -> I40172
    """

    name = path.name

    match = re.search(
        r"(I\d+)(?=\.nii(?:\.gz)?$)",
        name,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).upper()

    # fallback: cerca Ixxxxx ovunque nel filename
    match = re.search(
        r"(I\d+)",
        name,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).upper()

    return None


def detect_dataset_source(file_path, adni_root):
    """
    Restituisce la sottocartella del dataset, ad esempio:
        ADNI1_Complete_1Yr_3T
        ADNI1_Complete_2Yr_3T
        ADNI1_Complete_3Yr_3T
    """

    try:
        relative = file_path.relative_to(adni_root)

        if len(relative.parts) > 0:
            return relative.parts[0]

    except ValueError:
        pass

    return "UNKNOWN"


# ============================================================
# FILE INDEX
# ============================================================

def build_nifti_index(adni_root):
    """
    Cerca ricorsivamente tutti i file .nii e .nii.gz
    dentro la directory ADNI e costruisce:

        ImageID -> FilePath
    """

    print()
    print("=" * 70)
    print("SCANSIONE FILE NIFTI")
    print("=" * 70)

    print(f"ADNI root: {adni_root}")

    nifti_files = list(
        adni_root.rglob("*.nii")
    )

    nifti_files += list(
        adni_root.rglob("*.nii.gz")
    )

    print(
        f"File NIfTI trovati: {len(nifti_files)}"
    )

    image_index = {}

    no_image_id = []

    duplicate_image_ids = {}

    for file_path in nifti_files:

        image_id = extract_image_id_from_path(
            file_path
        )

        if image_id is None:
            no_image_id.append(file_path)
            continue

        if image_id in image_index:

            if image_id not in duplicate_image_ids:
                duplicate_image_ids[image_id] = [
                    image_index[image_id]
                ]

            duplicate_image_ids[image_id].append(
                file_path
            )

            # Manteniamo comunque il primo percorso trovato.
            continue

        image_index[image_id] = file_path

    print(
        f"File con ImageID riconosciuto: "
        f"{len(image_index)}"
    )

    if no_image_id:
        print(
            f"File senza ImageID riconosciuto: "
            f"{len(no_image_id)}"
        )

    if duplicate_image_ids:
        print(
            f"ImageID presenti in più percorsi: "
            f"{len(duplicate_image_ids)}"
        )

    return image_index


# ============================================================
# METADATA
# ============================================================

def load_metadata(metadata_paths):
    """
    Legge e concatena tutti i CSV metadata ADNI.
    """

    dataframes = []

    for metadata_path in metadata_paths:

        metadata_path = Path(metadata_path)

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Metadata CSV non trovato: "
                f"{metadata_path}"
            )

        print(
            f"Caricamento metadata: "
            f"{metadata_path}"
        )

        df = pd.read_csv(
            metadata_path,
            low_memory=False,
        )

        df["MetadataSource"] = (
            metadata_path.name
        )

        dataframes.append(df)

    metadata = pd.concat(
        dataframes,
        ignore_index=True,
    )

    print()
    print(
        f"Righe metadata totali: "
        f"{len(metadata)}"
    )

    return metadata


# ============================================================
# FILTER
# ============================================================

def filter_metadata(metadata):
    """
    Criteri FlowLet / ADNI:

    - Group = CN
    - Modality = MRI
    - Type contiene Pre-processed
    - Description contiene N3
    - Description contiene Scaled

    IMPORTANTE:
    NON filtriamo Visit=bl.
    Sono quindi ammesse visite longitudinali.
    """

    required_columns = [
        "Image Data ID",
        "Subject",
        "Group",
        "Age",
        "Visit",
        "Modality",
        "Description",
        "Type",
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in metadata.columns
    ]

    if missing_columns:
        raise ValueError(
            "Mancano colonne necessarie nei metadata: "
            + ", ".join(missing_columns)
        )

    df = metadata.copy()

    # --------------------------------------------------------
    # Group = CN
    # --------------------------------------------------------

    df = df[
        df["Group"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("CN")
    ]

    # --------------------------------------------------------
    # Modality = MRI
    # --------------------------------------------------------

    df = df[
        df["Modality"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("MRI")
    ]

    # --------------------------------------------------------
    # Type = Pre-processed
    # --------------------------------------------------------

    df = df[
        df["Type"]
        .astype(str)
        .str.contains(
            "Pre-processed",
            case=False,
            na=False,
        )
    ]

    # --------------------------------------------------------
    # N3 + Scaled
    # --------------------------------------------------------

    description = (
        df["Description"]
        .astype(str)
    )

    df = df[
        description.str.contains(
            "N3",
            case=False,
            na=False,
        )
        &
        description.str.contains(
            "Scaled",
            case=False,
            na=False,
        )
    ]

    # --------------------------------------------------------
    # Normalizza ImageID
    # --------------------------------------------------------

    df["ImageID"] = (
        df["Image Data ID"]
        .apply(normalize_image_id)
    )

    df = df[
        df["ImageID"].notna()
    ].copy()

    # --------------------------------------------------------
    # Rimuovi duplicati veri dello stesso ImageID
    # --------------------------------------------------------

    before = len(df)

    df = df.drop_duplicates(
        subset=["ImageID"],
        keep="first",
    )

    duplicates_removed = (
        before - len(df)
    )

    print()
    print("=" * 70)
    print("FILTRAGGIO METADATA")
    print("=" * 70)

    print(
        f"CN + MRI + Pre-processed + "
        f"N3 + Scaled: {len(df)}"
    )

    print(
        f"Duplicati ImageID eliminati: "
        f"{duplicates_removed}"
    )

    return df


# ============================================================
# BUILD CATALOG
# ============================================================

def build_catalog(
    filtered_metadata,
    image_index,
    adni_root,
):
    """
    Associa metadata e file NIfTI.
    """

    rows = []

    missing_files = []

    for _, row in filtered_metadata.iterrows():

        image_id = row["ImageID"]

        file_path = image_index.get(
            image_id
        )

        if file_path is None:
            missing_files.append(image_id)
            continue

        dataset_source = detect_dataset_source(
            file_path,
            adni_root,
        )

        output_row = {
            "FilePath": str(
                file_path.resolve()
            ),

            "SubjectID": str(
                row["Subject"]
            ).strip(),

            "Age": row["Age"],

            "Condition": str(
                row["Group"]
            ).strip(),

            "Visit": str(
                row["Visit"]
            ).strip(),

            "ImageID": image_id,

            "Description": str(
                row["Description"]
            ).strip(),

            "DatasetSource": (
                dataset_source
            ),

            "MetadataSource": row.get(
                "MetadataSource",
                "",
            ),
        }

        # Campi opzionali
        if "Sex" in row.index:
            output_row["Sex"] = row["Sex"]

        if "Acq Date" in row.index:
            output_row["AcqDate"] = (
                row["Acq Date"]
            )

        rows.append(output_row)

    catalog = pd.DataFrame(rows)

    if catalog.empty:
        raise RuntimeError(
            "Il catalogo finale è vuoto. "
            "Controlla metadata e struttura dei file."
        )

    # --------------------------------------------------------
    # Ordinamento
    # --------------------------------------------------------

    sort_columns = [
        col
        for col in [
            "SubjectID",
            "Visit",
            "ImageID",
        ]
        if col in catalog.columns
    ]

    catalog = catalog.sort_values(
        sort_columns
    ).reset_index(drop=True)

    print()
    print("=" * 70)
    print("MATCH METADATA <-> FILE")
    print("=" * 70)

    print(
        f"MRI associate correttamente: "
        f"{len(catalog)}"
    )

    print(
        f"Metadata senza file trovato: "
        f"{len(missing_files)}"
    )

    return catalog, missing_files


# ============================================================
# SUMMARY
# ============================================================

def print_summary(catalog):
    """
    Mostra riepilogo utile prima del preprocessing.
    """

    print()
    print("=" * 70)
    print("RIEPILOGO DATASET")
    print("=" * 70)

    total_images = len(catalog)

    total_subjects = (
        catalog["SubjectID"]
        .nunique()
    )

    print(
        f"Numero MRI:             "
        f"{total_images}"
    )

    print(
        f"Soggetti unici:         "
        f"{total_subjects}"
    )

    print(
        f"MRI medie per soggetto: "
        f"{total_images / total_subjects:.2f}"
    )

    print()
    print("MRI per dataset:")

    print(
        catalog["DatasetSource"]
        .value_counts()
        .to_string()
    )

    print()
    print("MRI per visita:")

    print(
        catalog["Visit"]
        .value_counts()
        .to_string()
    )

    images_per_subject = (
        catalog
        .groupby("SubjectID")
        .size()
        .sort_values(
            ascending=False
        )
    )

    print()
    print(
        "Numero massimo MRI "
        "per singolo soggetto:"
    )

    print(
        images_per_subject.head(20)
        .to_string()
    )

    # Controllo duplicati
    duplicate_image_ids = (
        catalog["ImageID"]
        .duplicated()
        .sum()
    )

    print()
    print(
        f"ImageID duplicati finali: "
        f"{duplicate_image_ids}"
    )

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Crea catalogo ADNI multi-visita "
            "per FlowLet."
        )
    )

    parser.add_argument(
        "--adni_root",
        default=(
            "/mnt/data/Palmisano/"
            "datasets/ADNI"
        ),
        help="Directory principale dei dataset ADNI.",
    )

    parser.add_argument(
        "--metadata_csv",
        nargs="+",
        required=True,
        help=(
            "Uno o più CSV metadata ADNI. "
            "Esempio: file 1Yr, 2Yr e 3Yr."
        ),
    )

    parser.add_argument(
        "--output_csv",
        default=(
            "/mnt/data/Palmisano/"
            "datasets/"
            "main_dataset_catalog_multi_visit.csv"
        ),
    )

    parser.add_argument(
        "--missing_csv",
        default=(
            "/mnt/data/Palmisano/"
            "datasets/"
            "missing_adni_images_multi_visit.csv"
        ),
    )

    args = parser.parse_args()

    adni_root = Path(
        args.adni_root
    )

    if not adni_root.exists():
        raise FileNotFoundError(
            f"Directory ADNI non trovata: "
            f"{adni_root}"
        )

    # --------------------------------------------------------
    # 1. Indicizza tutti i NIfTI
    # --------------------------------------------------------

    image_index = build_nifti_index(
        adni_root
    )

    # --------------------------------------------------------
    # 2. Carica metadata
    # --------------------------------------------------------

    metadata = load_metadata(
        args.metadata_csv
    )

    # --------------------------------------------------------
    # 3. Filtra
    # --------------------------------------------------------

    filtered = filter_metadata(
        metadata
    )

    # --------------------------------------------------------
    # 4. Associa file
    # --------------------------------------------------------

    catalog, missing_files = build_catalog(
        filtered,
        image_index,
        adni_root,
    )

    # --------------------------------------------------------
    # 5. Salva catalogo
    # --------------------------------------------------------

    output_csv = Path(
        args.output_csv
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    catalog.to_csv(
        output_csv,
        index=False,
    )

    print()
    print(
        f"Catalogo salvato in:\n"
        f"{output_csv}"
    )

    # --------------------------------------------------------
    # 6. Salva ImageID senza file
    # --------------------------------------------------------

    if missing_files:

        missing_df = pd.DataFrame(
            {
                "ImageID": missing_files
            }
        )

        missing_csv = Path(
            args.missing_csv
        )

        missing_df.to_csv(
            missing_csv,
            index=False,
        )

        print(
            f"\nImageID senza file salvati in:\n"
            f"{missing_csv}"
        )

    # --------------------------------------------------------
    # 7. Summary
    # --------------------------------------------------------

    print_summary(
        catalog
    )


if __name__ == "__main__":
    main()
