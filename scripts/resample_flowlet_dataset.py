from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_to_output


INPUT_DIR = Path("/home/ubuntu/work/Palmisano/datasets/HC")
OUTPUT_DIR = Path("/home/ubuntu/work/Palmisano/datasets/HC_FlowLet_2mm")

TARGET_SPACING = (2.0, 2.0, 2.0)
EXPECTED_SHAPE = (91, 109, 91)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(
    list(INPUT_DIR.glob("*.nii")) +
    list(INPUT_DIR.glob("*.nii.gz"))
)

print(f"MRI trovate: {len(files)}")

success = 0
errors = []

for i, input_path in enumerate(files, start=1):
    output_path = OUTPUT_DIR / input_path.name

    try:
        img = nib.load(input_path)

        resampled = resample_to_output(
            img,
            voxel_sizes=TARGET_SPACING,
            order=1
        )

        if resampled.shape != EXPECTED_SHAPE:
            raise ValueError(
                f"Shape inattesa: {resampled.shape}, "
                f"attesa {EXPECTED_SHAPE}"
            )

        nib.save(resampled, output_path)
        success += 1

        print(
            f"[{i}/{len(files)}] OK - "
            f"{input_path.name} -> {resampled.shape}"
        )

    except Exception as e:
        errors.append((input_path.name, str(e)))
        print(f"[{i}/{len(files)}] ERRORE - {input_path.name}: {e}")

print("\n==============================")
print("RESAMPLING COMPLETATO")
print("==============================")
print(f"Totale:   {len(files)}")
print(f"Successi: {success}")
print(f"Errori:   {len(errors)}")

if errors:
    print("\nFile con errori:")
    for filename, error in errors:
        print(f"- {filename}: {error}")
