import os
import tarfile
import glob

import nibabel as nib
import numpy as np
import torch
from skimage.transform import resize

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

TAR_PATH = r"C:\Users\zenop\Desktop\LLM\data\BraTS2021_Training_Data.tar"
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_PATH = os.path.join(PROCESSED_DIR, "tumor_masks.pt")

MIN_TUMOR_RATIO = 0.01
MAX_TUMOR_RATIO = 0.30
TARGET_SIZE = (64, 64)


def extract_tar(tar_path: str, dest_dir: str) -> None:
    os.makedirs(dest_dir, exist_ok=True)

    existing = glob.glob(os.path.join(dest_dir, "**", "*.nii.gz"), recursive=True)
    if existing:
        print(f"[Skip] {dest_dir} already has {len(existing)} .nii.gz files.")
        return

    if not os.path.isfile(tar_path):
        raise FileNotFoundError(f"Tar file not found: {tar_path}")

    print(f"[Extract] Extracting {tar_path}")
    print(f"          -> {dest_dir}")

    with tarfile.open(tar_path, "r:*") as tar:
        tar.extractall(path=dest_dir)

    extracted = glob.glob(os.path.join(dest_dir, "**", "*.nii.gz"), recursive=True)
    print(f"[Extract] Found {len(extracted)} .nii.gz files.")


def find_seg_files(raw_dir: str) -> list[str]:
    pattern = os.path.join(raw_dir, "**", "*_seg.nii.gz")
    files = sorted(glob.glob(pattern, recursive=True))
    print(f"[Search] Found {len(files)} segmentation files.")
    if files:
        for f in files[:3]:
            print(f"         example: {f}")
    return files


def extract_valid_slices(seg_path: str) -> list[np.ndarray]:
    nii = nib.load(seg_path)
    volume = nii.get_fdata()

    total_pixels = volume.shape[0] * volume.shape[1]
    valid_slices = []

    for z in range(volume.shape[2]):
        slice_2d = volume[:, :, z]
        binary_mask = (slice_2d > 0).astype(np.uint8)
        tumor_ratio = binary_mask.sum() / total_pixels

        if MIN_TUMOR_RATIO <= tumor_ratio <= MAX_TUMOR_RATIO:
            valid_slices.append(binary_mask)

    return valid_slices


def resize_mask(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    resized = resize(
        mask.astype(np.float32),
        target_size,
        order=0,
        mode="constant",
        cval=0,
        anti_aliasing=False,
        preserve_range=True,
    )
    resized = (resized > 0.5).astype(np.float32)
    return resized


def main():
    print("=" * 60)
    print("BraTS2021 Tumor Mask Extraction")
    print("=" * 60)

    extract_tar(TAR_PATH, RAW_DIR)

    seg_files = find_seg_files(RAW_DIR)
    if not seg_files:
        raise FileNotFoundError(
            f"No *_seg.nii.gz files found in {RAW_DIR}."
        )

    all_masks = []

    for i, seg_path in enumerate(seg_files):
        case_name = os.path.basename(os.path.dirname(seg_path))
        print(f"[{i+1}/{len(seg_files)}] Processing {case_name} ...", end=" ")

        valid_slices = extract_valid_slices(seg_path)
        resized_masks = [resize_mask(s, TARGET_SIZE) for s in valid_slices]

        print(f"kept {len(resized_masks)} slices (of {len(valid_slices)} valid)")
        all_masks.extend(resized_masks)

    if not all_masks:
        raise ValueError("No valid slices extracted.")

    print(f"\n[Summary] Extracted {len(all_masks)} slices total.")

    masks_np = np.stack(all_masks, axis=0)
    masks_np = masks_np[:, np.newaxis, :, :]
    masks_tensor = torch.from_numpy(masks_np).float()

    print(f"[Tensor] shape={masks_tensor.shape}, dtype={masks_tensor.dtype}")
    print(f"[Tensor] range: min={masks_tensor.min().item():.3f}, max={masks_tensor.max().item():.3f}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    torch.save(masks_tensor, OUTPUT_PATH)
    print(f"[Saved] {OUTPUT_PATH}")

    n_slices = masks_tensor.shape[0]
    pos_ratio = masks_tensor.mean().item()
    print(f"[Stats] Total slices: {n_slices}")
    print(f"[Stats] Mean tumor pixel ratio: {pos_ratio*100:.2f}%")
    print("=" * 60)
    print("Done!")


if __name__ == "__main__":
    main()
