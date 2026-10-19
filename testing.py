#-------------------------------------Imports Libraries--------------------------------------------
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, label
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from training import VariationalAutoencoder

#------------------------------------- Configuration-----------------------------------------------

IMAGE_SIZE = 256
LATENT_DIM = 10
BATCH_SIZE = 32

MANUAL_THRESHOLD = 20
MIN_AREA = 100
CLOSING_SIZE = 3

DATASET_DIR = Path("PATH_TO_YOUR_DATASET")
TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = Path("PATH_TO_YOUR_TEST_IMAGES")
CHECKPOINT_PATH = Path("models/vae_model.pth")

OUTPUT_DIR = Path("results")
CSV_PATH = OUTPUT_DIR / "folder_results.csv"
HIGHLIGHT_DIR = OUTPUT_DIR / "highlighted"
MASK_DIR = OUTPUT_DIR / "masks"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),transforms.ToTensor(),])

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

#------------------------------------- Load the trained VAE-------------------------------------------
def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Train the model first or provide the checkpoint path.")

    model = VariationalAutoencoder().to(DEVICE)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True,)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    print(f"Model loaded on {DEVICE}")
    return model
#------------------------------------- Load reference dataset--------------------------------------
def load_reference_data():
    if not TRAIN_DIR.is_dir():
        raise FileNotFoundError(f"Training reference folder not found: {TRAIN_DIR}")

    train_dataset = datasets.ImageFolder(root=str(TRAIN_DIR), transform=transform,)

    if len(train_dataset) == 0:
        raise ValueError("No training images were found.")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(),)

    return train_dataset, train_loader

#-------------------------------------Extract latent means for reference images---------------------
def extract_training_mu(model, train_loader):
    latent_vectors = []

    with torch.no_grad():
        for images, labels in tqdm(train_loader, desc="Extracting training features"):
            images = images.to(DEVICE)
            recon, mu, logvar = model(images)
            latent_vectors.append(mu.cpu().numpy())

    if not latent_vectors:
        raise ValueError("Could not extract training latent vectors.")

    train_mu = np.concatenate(latent_vectors, axis=0)

    if train_mu.shape[1] != LATENT_DIM:
        raise ValueError(f"Expected latent dimension {LATENT_DIM}; "
            f"received {train_mu.shape[1]}.")

    return train_mu
#-------------------------------------Mahalanobis distance and Top-10 retrieval----------------------

def calculate_covariance_inverse(train_mu):
    covariance = np.cov(train_mu, rowvar=False)
    covariance += 1e-6 * np.eye(train_mu.shape[1])
    return np.linalg.pinv(covariance)


def get_top10_mahalanobis(train_mu, test_mu, covariance_inverse, train_dataset):
    difference = train_mu - test_mu.reshape(1, -1)

    squared_distances = np.einsum("ij,jk,ik->i", difference, covariance_inverse, difference,)

    distances = np.sqrt(np.maximum(squared_distances, 0.0))
    indices = np.argsort(distances)[:min(10, len(distances))]

    return [{ "path": train_dataset.samples[int(i)][0], "distance": float(distances[i]),} for i in indices]

#-------------------------------------Extract latent mean for one test image-------------------------
def extract_test_mu(model, image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        recon, mu, logvar = model(image_tensor)

    return mu.squeeze(0).cpu().numpy()
#------------------------------------- SSIM ranking-----------------------------------------------------
def load_grayscale(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    return np.asarray(image, dtype=np.uint8)


def rank_by_ssim(test_path, candidates):
    test_image = load_grayscale(test_path)
    ranked = []

    for candidate in candidates:
        reference_image = load_grayscale(candidate["path"])

        score = ssim(test_image, reference_image, data_range=255,)
        ranked.append({**candidate, "ssim": float(score),})

    return sorted(ranked,key=lambda item: item["ssim"],reverse=True,)

#------------------------------------- localization--------------------------------------
def localize(test_path, reference_path):
    test_image = Image.open(test_path).convert("RGB")
    reference_image = Image.open(reference_path).convert("RGB")

    test_image = test_image.resize((IMAGE_SIZE, IMAGE_SIZE))
    reference_image = reference_image.resize((IMAGE_SIZE, IMAGE_SIZE))

    test_array = np.asarray(test_image, dtype=np.uint8)
    reference_array = np.asarray(reference_image, dtype=np.uint8)

    difference = np.abs(test_array.astype(np.float32) - reference_array.astype(np.float32)).mean(axis=2)

    mask = difference >= MANUAL_THRESHOLD

    mask = binary_opening(mask)
    mask = binary_closing(mask,structure=np.ones((CLOSING_SIZE, CLOSING_SIZE), dtype=bool,),)

    components, count = label(mask)
    final_mask = np.zeros_like(mask, dtype=bool)
    largest_area = 0

    for component_id in range(1, count + 1):
        component = components == component_id
        area = int(component.sum())

        if area >= MIN_AREA and area > largest_area:
            largest_area = area
            final_mask = component

    final_pixels = int(final_mask.sum())
    percentage = 100.0 * final_pixels / final_mask.size

    highlighted = test_array.copy()
    highlighted[final_mask] = [255, 0, 0]

    return final_pixels, percentage, final_mask, highlighted

def find_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError( f"Test folder not found: {folder}")

    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    HIGHLIGHT_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()
    train_dataset, train_loader = load_reference_data()

    train_mu = extract_training_mu(model, train_loader)
    covariance_inverse = calculate_covariance_inverse(train_mu)

    test_images = find_images(TEST_DIR)

    if not test_images:
        raise ValueError(f"No test images found in {TEST_DIR}")

    results = []

    for test_path in tqdm(test_images, desc="Processing test images"):
        try:
            test_mu = extract_test_mu(model, test_path)

            top10 = get_top10_mahalanobis(train_mu, test_mu, covariance_inverse, train_dataset,)
            ranked = rank_by_ssim(test_path, top10)

            if not ranked:
                continue

            top1 = ranked[0]
            reference_path = top1["path"]

            pixels, percentage, mask, highlighted = localize(test_path, reference_path,)

            prediction = "OOD" if pixels >= MIN_AREA else "ID"

            relative_path = test_path.relative_to(TEST_DIR)
            safe_name = "__".join(relative_path.parts)
            stem = Path(safe_name).stem

            highlight_path = HIGHLIGHT_DIR / f"{stem}_highlight.png"
            mask_path = MASK_DIR / f"{stem}_mask.png"

            Image.fromarray(highlighted).save(highlight_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)

            row = {"Test_Image": str(test_path),
                "Top1_Mahalanobis_Image": top10[0]["path"],
                "Top1_Mahalanobis_Distance": top10[0]["distance"],
                "Top1_SSIM_Image": reference_path,
                "Top1_SSIM": top1["ssim"],
                "Final_Pixels": pixels,
                "Highlighted_Percentage": percentage,
                "Prediction": prediction,
                "Highlighted_Image": str(highlight_path),
                "Mask_Image": str(mask_path), }

            for rank, candidate in enumerate(ranked, start=1):
                row[f"SSIM_Rank_{rank}_Image"] = candidate["path"]
                row[f"SSIM_Rank_{rank}_Score"] = candidate["ssim"]

            results.append(row)

        except Exception as error:
            print(f"\nError processing {test_path}: {error}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(CSV_PATH, index=False)

    if not results_df.empty:
        print("OOD predictions:", int((results_df["Prediction"] == "OOD").sum()),)
        print("ID predictions:", int((results_df["Prediction"] == "ID").sum()),)


if __name__ == "__main__":
    main()

