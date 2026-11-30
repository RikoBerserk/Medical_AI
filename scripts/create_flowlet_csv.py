from pathlib import Path
import csv

MRI_DIR = Path("/home/ubuntu/work/Palmisano/datasets/HC")
OUTPUT = Path("/home/ubuntu/work/Palmisano/datasets/flowlet_HC.csv")

files = sorted(
    list(MRI_DIR.glob("*.nii")) +
    list(MRI_DIR.glob("*.nii.gz"))
)

with open(OUTPUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["SubjectID", "FilePath"])

    for i, path in enumerate(files, start=1):
        writer.writerow([
            f"HC_{i:04d}",
            str(path.resolve())
        ])

print(f"MRI inserite: {len(files)}")
print(f"CSV salvato in: {OUTPUT}")
