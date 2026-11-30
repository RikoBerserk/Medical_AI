import nibabel as nib
from nibabel.processing import resample_to_output

input_path = (
    "/home/ubuntu/work/Palmisano/datasets/HC/"
    "mni_brain_OAS2_0069_MR1_mpr-1.nifti.nii.gz"
)

output_path = (
    "/home/ubuntu/work/Palmisano/datasets/"
    "TEST_resampled_2mm.nii.gz"
)

# Caricamento MRI originale
img = nib.load(input_path)

print("=== ORIGINALE ===")
print("Shape:", img.shape)
print("Voxel spacing:", img.header.get_zooms()[:3])
print("Affine:")
print(img.affine)

# Resampling a voxel isotropici da 2 mm
resampled = resample_to_output(
    img,
    voxel_sizes=(2.0, 2.0, 2.0),
    order=1
)

print("\n=== RESAMPLED ===")
print("Shape:", resampled.shape)
print("Voxel spacing:", resampled.header.get_zooms()[:3])
print("Affine:")
print(resampled.affine)

# Salvataggio
nib.save(resampled, output_path)

print("\nSalvata in:")
print(output_path)
