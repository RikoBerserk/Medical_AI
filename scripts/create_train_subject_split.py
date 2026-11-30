from pathlib import Path

SOURCE = Path(
    "/mnt/data/Palmisano/Medical_AI/external/FlowLet/scripts/train.py"
)

DEST = Path(
    "/mnt/data/Palmisano/Medical_AI/external/FlowLet/scripts/train_subject_split.py"
)

text = SOURCE.read_text()


if "import pandas as pd" not in text:
    marker = "import argparse\n"

    if marker not in text:
        raise RuntimeError("Non trovo 'import argparse' in train.py")

    text = text.replace(
        marker,
        marker + "import pandas as pd\n",
        1,
    )

# ============================================================
# 2. AGGIUNGE GLI ARGOMENTI TRAIN / VAL CSV
# ============================================================

if "--train_metadata_csv" not in text:

    marker = '''    parser.add_argument("--metadata_csv", type=str, default=None,
                        help="Path to the metadata CSV file. If provided, this overrides --data_folder and uses the CSV for file paths and conditions.")
'''

    addition = marker + '''
    parser.add_argument(
        "--train_metadata_csv",
        type=str,
        default=None,
        help="Predefined training metadata CSV for subject-level split."
    )

    parser.add_argument(
        "--val_metadata_csv",
        type=str,
        default=None,
        help="Predefined validation metadata CSV for subject-level split."
    )
'''

    if marker not in text:
        raise RuntimeError(
            "Non trovo il blocco --metadata_csv atteso."
        )

    text = text.replace(
        marker,
        addition,
        1,
    )

# ============================================================
# 3. SOSTITUISCE IL BLOCCO DI SPLIT CSV
# ============================================================

start_marker = '''        # --- Choose Dataset Loading Method ---
        if args.metadata_csv:
'''

end_marker = '''        else:
            # --- Use Filename Parsing Method ---
'''

if "Using predefined subject-level train/validation CSV split." not in text:

    start = text.find(start_marker)

    if start == -1:
        raise RuntimeError(
            "Non trovo l'inizio del blocco dataset."
        )

    end = text.find(
        end_marker,
        start
    )

    if end == -1:
        raise RuntimeError(
            "Non trovo la fine del blocco dataset CSV."
        )

    new_block = '''        # --- Choose Dataset Loading Method ---

        if args.train_metadata_csv and args.val_metadata_csv:

            logger.info(
                "Using predefined subject-level train/validation CSV split."
            )

            logger.info(
                f"Train CSV: {args.train_metadata_csv}"
            )

            logger.info(
                f"Validation CSV: {args.val_metadata_csv}"
            )

            if not os.path.exists(args.train_metadata_csv):
                raise FileNotFoundError(
                    f"Train CSV not found: {args.train_metadata_csv}"
                )

            if not os.path.exists(args.val_metadata_csv):
                raise FileNotFoundError(
                    f"Validation CSV not found: {args.val_metadata_csv}"
                )

            # ----------------------------------------------------
            # GLOBAL CONDITION RANGES
            # ----------------------------------------------------

            train_meta_df = pd.read_csv(
                args.train_metadata_csv
            )

            val_meta_df = pd.read_csv(
                args.val_metadata_csv
            )

            combined_meta_df = pd.concat(
                [
                    train_meta_df,
                    val_meta_df,
                ],
                ignore_index=True,
            )

            condition_ranges = {}

            for var in args.condition_vars:

                if var not in combined_meta_df.columns:
                    raise ValueError(
                        f"Condition variable '{var}' "
                        f"not found in metadata CSVs."
                    )

                values = pd.to_numeric(
                    combined_meta_df[var],
                    errors="coerce",
                ).dropna()

                if len(values) == 0:
                    raise ValueError(
                        f"No valid values found for "
                        f"condition variable '{var}'."
                    )

                condition_ranges[var] = {
                    "min": float(values.min()),
                    "max": float(values.max()),
                }

            logger.info(
                f"Global condition ranges: "
                f"{condition_ranges}"
            )

            # ----------------------------------------------------
            # TRAIN DATASET
            # ----------------------------------------------------

            train_full_dataset = BrainMRIDatasetCSV(
                metadata_path=args.train_metadata_csv,
                transform=None,
                model_input_size=tuple(
                    args.model_input_size
                ),
                filepath_col="FilePath",
                subject_id_col="SubjectID",
                condition_cols=args.condition_vars,
                filter_col=args.csv_filter_col,
                filter_value=args.csv_filter_value,
            )

            # ----------------------------------------------------
            # VALIDATION DATASET
            # ----------------------------------------------------

            val_full_dataset = BrainMRIDatasetCSV(
                metadata_path=args.val_metadata_csv,
                transform=None,
                model_input_size=tuple(
                    args.model_input_size
                ),
                filepath_col="FilePath",
                subject_id_col="SubjectID",
                condition_cols=args.condition_vars,
                filter_col=args.csv_filter_col,
                filter_value=args.csv_filter_value,
            )

            if len(train_full_dataset) == 0:
                raise RuntimeError(
                    "Training dataset is empty."
                )

            if len(val_full_dataset) == 0:
                raise RuntimeError(
                    "Validation dataset is empty."
                )

            # Stessi range per train e validation
            train_full_dataset.condition_ranges = (
                condition_ranges
            )

            val_full_dataset.condition_ranges = (
                condition_ranges
            )

            # TransformedSubset della repo FlowLet
            # si aspetta un torch.utils.data.Subset.
            train_subset = torch.utils.data.Subset(
                train_full_dataset,
                list(
                    range(
                        len(train_full_dataset)
                    )
                ),
            )

            val_subset = torch.utils.data.Subset(
                val_full_dataset,
                list(
                    range(
                        len(val_full_dataset)
                    )
                ),
            )

            train_dataset = TransformedSubset(
                train_subset,
                train_transform,
            )

            val_dataset = TransformedSubset(
                val_subset,
                val_transform,
            )

            logger.info(
                f"Subject-level split loaded: "
                f"{len(train_dataset)} train MRI, "
                f"{len(val_dataset)} validation MRI."
            )

        elif args.metadata_csv:

            logger.info(
                f"Using CSV metadata from: "
                f"{args.metadata_csv}"
            )

            if not os.path.exists(args.metadata_csv):
                raise FileNotFoundError(
                    f"Metadata CSV file not found: "
                    f"{args.metadata_csv}"
                )

            full_dataset = BrainMRIDatasetCSV(
                metadata_path=args.metadata_csv,
                transform=None,
                model_input_size=tuple(
                    args.model_input_size
                ),
                filepath_col="FilePath",
                subject_id_col="SubjectID",
                condition_cols=args.condition_vars,
                filter_col=args.csv_filter_col,
                filter_value=args.csv_filter_value,
            )

            condition_ranges = (
                full_dataset.condition_ranges
            )

            if len(full_dataset) == 0:
                raise RuntimeError(
                    "Dataset is empty after loading "
                    "from CSV (and filtering)."
                )

            val_split = max(
                0.0,
                min(
                    1.0,
                    args.val_split,
                ),
            )

            if val_split == 0.0 or val_split == 1.0:

                logger.warning(
                    f"Validation split is "
                    f"{val_split}, dataset will not "
                    f"be split."
                )

                if val_split == 0.0:

                    train_dataset = TransformedSubset(
                        full_dataset,
                        train_transform,
                    )

                    val_dataset = (
                        torch.utils.data.TensorDataset(
                            torch.empty(0)
                        )
                    )

                else:

                    val_dataset = TransformedSubset(
                        full_dataset,
                        val_transform,
                    )

                    train_dataset = (
                        torch.utils.data.TensorDataset(
                            torch.empty(0)
                        )
                    )

            else:

                train_size = int(
                    (1.0 - val_split)
                    * len(full_dataset)
                )

                val_size = (
                    len(full_dataset)
                    - train_size
                )

                logger.info(
                    f"Splitting CSV dataset: "
                    f"{train_size} train, "
                    f"{val_size} validation samples."
                )

                if (
                    train_size == 0
                    or val_size == 0
                ):
                    raise ValueError(
                        "Dataset split resulted in "
                        "zero samples for train or "
                        "validation."
                    )

                generator = (
                    torch.Generator()
                    .manual_seed(args.seed)
                )

                train_subset, val_subset = (
                    random_split(
                        full_dataset,
                        [
                            train_size,
                            val_size,
                        ],
                        generator=generator,
                    )
                )

                train_dataset = TransformedSubset(
                    train_subset,
                    train_transform,
                )

                val_dataset = TransformedSubset(
                    val_subset,
                    val_transform,
                )

'''

    text = (
        text[:start]
        + new_block
        + text[end:]
    )

# ============================================================
# SALVATAGGIO
# ============================================================

DEST.write_text(text)

print("=" * 70)
print("FILE CREATO CORRETTAMENTE")
print("=" * 70)
print(DEST)
print()
print("Originale lasciato invariato:")
print(SOURCE)
