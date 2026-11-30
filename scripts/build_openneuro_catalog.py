#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

RAW_DIR = Path(
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/raw"
)

METADATA = Path(
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/metadata/"
    "openneuro_metadata_normalized.csv"
)

OUTPUT = Path(
    "/mnt/data/Palmisano/datasets/OpenNeuro_T1/metadata/"
    "openneuro_catalog.csv"
)


def main():

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"Raw directory not found: {RAW_DIR}"
        )

    if not METADATA.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA}"
        )

    metadata = pd.read_csv(METADATA)

    print("=" * 70)
    print("OPENNEURO CATALOG")
    print("=" * 70)

    print(
        f"Metadata rows available: {len(metadata)}"
    )

    # ---------------------------------------------------------
    # Trova tutti i T1
    # ---------------------------------------------------------

    nii_files = sorted(
        list(RAW_DIR.glob("*_T1w.nii"))
        + list(RAW_DIR.glob("*_T1w.nii.gz"))
    )

    print(
        f"T1 NIfTI found:          {len(nii_files)}"
    )

    rows = []
    missing_metadata = []

    for file_path in nii_files:

        # sub-21024_T1w.nii -> sub-21024
        name = file_path.name

        if name.endswith(".nii.gz"):
            subject_id = name[:-7]
        else:
            subject_id = name[:-4]

        subject_id = subject_id.replace(
            "_T1w",
            ""
        )

        matches = metadata[
            metadata["SubjectID"].astype(str)
            == subject_id
        ]

        if len(matches) == 0:
            missing_metadata.append(
                subject_id
            )
            continue

        # In caso di duplicati nei metadata prendiamo
        # la prima riga compatibile.
        row = matches.iloc[0]

        age = pd.to_numeric(
            row["Age"],
            errors="coerce"
        )

        if pd.isna(age):
            print(
                f"WARNING: no valid age for "
                f"{subject_id}"
            )
            continue

        rows.append(
            {
                "FilePath": str(
                    file_path.resolve()
                ),
                "SubjectID": subject_id,
                "Age": float(age),
                "Condition": "OpenNeuro",
                "Sex": row.get(
                    "Sex",
                    ""
                ),
                "DatasetSource": row.get(
                    "DatasetSource",
                    "OpenNeuro"
                ),
            }
        )

    catalog = pd.DataFrame(rows)

    catalog = catalog.sort_values(
        "SubjectID"
    ).reset_index(drop=True)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    catalog.to_csv(
        OUTPUT,
        index=False
    )

    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)

    print(
        f"T1 total:               {len(nii_files)}"
    )

    print(
        f"T1 matched to metadata: {len(catalog)}"
    )

    print(
        f"Missing metadata:        {len(missing_metadata)}"
    )

    if len(catalog) > 0:

        print(
            f"Minimum age:             "
            f"{catalog['Age'].min():.2f}"
        )

        print(
            f"Maximum age:             "
            f"{catalog['Age'].max():.2f}"
        )

        print(
            f"Mean age:                "
            f"{catalog['Age'].mean():.2f}"
        )

    if missing_metadata:

        print()
        print(
            "Subjects without metadata:"
        )

        for subject in missing_metadata:
            print(
                f"  {subject}"
            )

    print()
    print(
        f"Catalog saved to:\n{OUTPUT}"
    )


if __name__ == "__main__":
    main()

