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
#  PARAMETERS

IMAGE_SIZE = 256
TOP_K = 10
TOLERANCE = 0.20
INITIAL_WINDOW_SIZE = 3
WINDOW_SIZE = 3
MANUAL_THRESHOLD = 10
MIN_AREA = 100
MERGE_DISTANCE = 10
CLOSING_SIZE = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_EXTENSIONS = (".png",".jpg",".jpeg",".bmp",".tif",".tiff")

def load_rgb_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

    return np.asarray(image, dtype=np.uint8)


def image_to_tensor(image):
   
    image = image.astype(np.float32) / 255.0

    tensor = torch.from_numpy(image)

    tensor = tensor.permute(2, 0, 1)

    tensor = tensor.unsqueeze(0)

    return tensor.to(DEVICE)

def extract_latent_mu(vae, image):

    tensor = image_to_tensor(image)

    with torch.no_grad():

        encoder_output = vae.encoder(tensor)

        mu = encoder_output[0]

    return mu.detach().cpu().numpy().reshape(-1)
def calculate_mahalanobis_parameters(all_mu):

    if isinstance(all_mu, torch.Tensor):
        all_mu = all_mu.detach().cpu().numpy()

    all_mu = np.asarray(all_mu, dtype=np.float64)

    covariance_matrix = np.cov(all_mu, rowvar=False)

    covariance_matrix = np.atleast_2d(covariance_matrix)

    covariance_inverse = np.linalg.pinv(covariance_matrix)

    return covariance_inverse
def calculate_mahalanobis_distances(test_mu, all_mu, covariance_inverse):

    test_mu = np.asarray(test_mu, dtype=np.float64)

    if isinstance(all_mu, torch.Tensor):
        all_mu = all_mu.detach().cpu().numpy()

    all_mu = np.asarray(all_mu, dtype=np.float64)

    differences = all_mu - test_mu

    distances_squared = np.einsum("ij,jk,ik->i", differences, covariance_inverse, differences)

    distances_squared = np.maximum(distances_squared, 0.0)

    return np.sqrt(distances_squared)


def retrieve_top_k_references(distances, train_image_paths):
   
    k = min(TOP_K, len(distances))

    top_indices = np.argsort(distances)[:k]

    top_paths = [train_image_paths[index]for index in top_indices]

    top_distances = distances[top_indices]

    return top_indices, top_paths, top_distances

def calculate_grayscale_ssim(test_image, reference_image):

    test_gray = np.mean(test_image.astype(np.float32),axis=2)

    reference_gray = np.mean(reference_image.astype(np.float32), axis=2)

    score = structural_similarity(test_gray, reference_gray, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)

    return float(score)

def select_top1_reference(test_image, top_paths, top_indices, all_mahalanobis_distances):
    best_ssim = -np.inf

    best_reference = None

    best_reference_path = None

    best_reference_index = None

    best_mahalanobis = None

    for index, reference_path in zip(top_indices, top_paths):

        reference_image = load_rgb_image(reference_path)

        ssim_score = calculate_grayscale_ssim(test_image, reference_image)

        if ssim_score > best_ssim:

            best_ssim = ssim_score

            best_reference = reference_image

            best_reference_path = str(reference_path)

            best_reference_index = int(index)

            best_mahalanobis = float(all_mahalanobis_distances[index])

    return (best_reference, best_reference_path, best_reference_index, best_ssim, best_mahalanobis)

def calculate_rgb_euclidean_distance(test_image, reference_image):

    test_array = test_image.astype(np.float64)

    reference_array = reference_image.astype(np.float64)

    difference = test_array - reference_array

    distance = np.sqrt(np.sum(difference ** 2))

    return float(distance)

def calculate_image_scores(image_path, vae,all_mu,train_image_paths,covariance_inverse):

    test_image = load_rgb_image(image_path)

    test_mu = extract_latent_mu(vae, test_image)

    distances = calculate_mahalanobis_distances(test_mu, all_mu, covariance_inverse)

    top_indices, top_paths, top_distances = (retrieve_top_k_references( distances, train_image_paths))

    (best_reference, best_reference_path, best_reference_index, best_ssim, best_mahalanobis) = select_top1_reference(
        test_image, top_paths, top_indices, distances)

    rgb_distance = calculate_rgb_euclidean_distance(test_image, best_reference)

    return {"d_ssim": best_ssim, "d_mahalanobis": best_mahalanobis, "d_rgb": rgb_distance, "test_image": test_image,
        "top1_reference": best_reference, "top1_reference_path": best_reference_path, "top1_reference_index": best_reference_index,
        "top_k_indices": top_indices, "top_k_paths": [str(path) for path in top_paths], "top_k_mahalanobis": top_distances}
def get_spawn_frame(image_path):
    
    filename = Path(image_path).stem

    match = re.search(r"SpawnFrame[_-]?(\d+)",filename,re.IGNORECASE)

    if match:
        return int(match.group(1))

    return float("inf")


def natural_sort_key(image_path):
   
    filename = Path(image_path).name

    return [int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", filename)]


def sort_image_paths(image_paths):
   
    return sorted(image_paths, key=lambda path: (get_spawn_frame(path), natural_sort_key(path)))

def discover_segment_folders(main_folder):

    main_folder = Path(main_folder)

    segment_folders = []

    for folder in main_folder.iterdir():

        if folder.is_dir() and folder.name.lower() not in {"ground_truth","gt","masks","prototypes","memory_images"}:

            segment_folders.append(folder)

    return sorted(segment_folders, key=lambda folder: natural_sort_key(folder.name))
def get_segment_images(segment_folder):

    segment_folder = Path(segment_folder)

    image_paths = []

    excluded_folders = {"ground_truth", "gt", "masks", "prototypes", "memory_images"}

    for image_path in segment_folder.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative_parts = [part.lower()
            for part in image_path.relative_to(segment_folder).parts[:-1]]

        if any(part in excluded_folders for part in relative_parts):
            continue

        if get_actual_label(image_path) not in ("ID", "OOD"):
            continue

        image_paths.append(image_path)

    return sort_image_paths(image_paths)
def get_actual_label(image_path):

    filename = Path(image_path).stem.upper()

    if re.search(r"(^|[_-])OOD($|[_-])", filename):
        return "OOD"

    if re.search(r"(^|[_-])ID($|[_-])", filename):
        return "ID"

    return None

def generate_localization_mask(test_image, reference_image):

    test_array = test_image.astype(np.float32)

    reference_array = reference_image.astype(np.float32)

    absolute_difference = np.abs(test_array - reference_array)

    difference_gray = np.mean(absolute_difference, axis=2)

    binary_mask = (difference_gray >= MANUAL_THRESHOLD)

    opening_structure = np.ones((3, 3), dtype=bool)

    binary_mask = binary_opening(binary_mask, structure=opening_structure)

    dilation_size = 2 * MERGE_DISTANCE + 1

    dilation_structure = np.ones((dilation_size, dilation_size), dtype=bool)

    binary_mask = binary_dilation(binary_mask, structure=dilation_structure)

    labeled_mask, number_of_components = label(binary_mask)

    final_mask = np.zeros(binary_mask.shape, dtype=bool)

    if number_of_components > 0:

        component_sizes = np.bincount(labeled_mask.ravel())

        component_sizes[0] = 0

        largest_component = np.argmax(component_sizes)

        largest_area = component_sizes[largest_component]

        if largest_area >= MIN_AREA:

            final_mask = (labeled_mask == largest_component)

    if CLOSING_SIZE > 1:

        closing_structure = np.ones((CLOSING_SIZE, CLOSING_SIZE), dtype=bool)

        final_mask = binary_closing(final_mask, structure=closing_structure)

    final_mask = final_mask.astype(np.uint8)

    highlighted_image = test_image.copy()

    highlighted_image[final_mask == 1] = [255, 0, 0]

    return final_mask, highlighted_image


def calibrate_initial_window(calibration_images, vae, all_mu, train_image_paths, covariance_inverse):

    calibration_records = []

    rgb_window = []

    for image_path in calibration_images:

        scores = calculate_image_scores(image_path, vae, all_mu, train_image_paths, covariance_inverse)

        rgb_window.append(scores["d_rgb"])

        calibration_records.append({"image_path": str(image_path), "d_ssim": scores["d_ssim"], "d_mahalanobis": scores["d_mahalanobis"],

            "d_rgb": scores["d_rgb"], "top1_reference_path": scores[ "top1_reference_path"]})

    return calibration_records, rgb_window


def process_one_segment(
    segment_folder, vae, all_mu, train_image_paths, covariance_inverse
):

    segment_folder = Path(segment_folder)

    image_paths = get_segment_images(segment_folder)

    # Select ID images for initial calibration
    id_images = [
        path for path in image_paths
        if get_actual_label(path) == "ID"
    ]

    id_images = sort_image_paths(id_images)

    # First three ID images for calibration
    calibration_images = id_images[:INITIAL_WINDOW_SIZE]

    if len(calibration_images) < INITIAL_WINDOW_SIZE:
        raise ValueError(
            f"{segment_folder.name} has only {len(calibration_images)} "
            f"ID images. At least {INITIAL_WINDOW_SIZE} are required."
        )

    calibration_paths = {
        str(path.resolve()) for path in calibration_images
    }

    calibration_records, rgb_window = calibrate_initial_window(
        calibration_images,
        vae,
        all_mu,
        train_image_paths,
        covariance_inverse
    )

    # Remaining ID and OOD images in chronological order
    processing_images = [
        path for path in image_paths
        if str(path.resolve()) not in calibration_paths
    ]

    processing_images = sort_image_paths(processing_images)

    detection_records = []
    predicted_masks = {}
    

    for image_path in processing_images:

        scores = calculate_image_scores(
            image_path,
            vae,
            all_mu,
            train_image_paths,
            covariance_inverse
        )

        d_ssim = scores["d_ssim"]
        d_mahalanobis = scores["d_mahalanobis"]
        d_rgb = scores["d_rgb"]

        # Calculate current threshold
        threshold_used = max(rgb_window) * (1.0 + TOLERANCE)

        # Make ID/OOD prediction
        if d_rgb > threshold_used:
            prediction = "OOD"
        else:
            prediction = "ID"

        # Update window only for predicted ID images
        if prediction == "ID":

            rgb_window.append(d_rgb)

            if len(rgb_window) > WINDOW_SIZE:
                rgb_window.pop(0)

        # Localization only for predicted OOD images
        if prediction == "OOD":

            predicted_mask, highlighted_image = generate_localization_mask(scores["test_image"], scores["top1_reference"])

            predicted_masks[str(image_path)] = predicted_mask
            

        # Store detection results
        detection_records.append({
            "image_path": str(image_path),
            "actual_label": get_actual_label(image_path),
            "prediction": prediction,
            "d_ssim": d_ssim,
            "d_mahalanobis": d_mahalanobis,
            "d_rgb": d_rgb,
            "threshold_used": threshold_used,
            "top1_reference_path": scores["top1_reference_path"]
        })

    return {
        "segment_name": segment_folder.name,
        "calibration_images": [str(path) for path in calibration_images],
        "calibration_records": calibration_records,
        "initial_rgb_window": [
            float(record["d_rgb"])
            for record in calibration_records
        ],
        "detection_records": detection_records,
        "predicted_masks": predicted_masks,
        
    }

def run_ood_pipeline(main_folder, vae, all_mu, train_image_paths):

    main_folder = Path(main_folder)

    vae = vae.to(DEVICE)
    vae.eval()

    if isinstance(all_mu, torch.Tensor):
        all_mu = all_mu.detach().cpu().numpy()

    all_mu = np.asarray(all_mu, dtype=np.float64)

    train_image_paths = [Path(path) for path in train_image_paths]

    covariance_inverse = calculate_mahalanobis_parameters(all_mu)

    segment_folders = discover_segment_folders(main_folder)

    results = {"segments": {}}

    for segment_folder in segment_folders:

        segment_result = process_one_segment(segment_folder,  vae, all_mu, train_image_paths, covariance_inverse)

        results["segments"][segment_folder.name] = segment_result

    return results
MAIN_FOLDER = "path/to/your/Main_Folder"

results = run_ood_pipeline(MAIN_FOLDER, vae, all_mu, train_image_paths)
