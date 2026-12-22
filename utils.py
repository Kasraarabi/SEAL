import torch
from torchvision import transforms
from datasets import load_dataset
import math
from PIL import Image, ImageFilter, ImageDraw
import random
import numpy as np
import copy
from typing import Any, Mapping
import json
import scipy
import zlib
import io
from tqdm import tqdm


def read_json(filename: str) -> Mapping[str, Any]:
    """Returns a Python dict representation of JSON object at input file."""
    with open(filename) as fp:
        return json.load(fp)
    

def set_random_seed(seed=0):
    torch.manual_seed(seed + 0)
    torch.cuda.manual_seed(seed + 1)
    torch.cuda.manual_seed_all(seed + 2)
    np.random.seed((seed + 3) % 2**32)
    torch.cuda.manual_seed_all(seed + 4)
    random.seed(seed + 5)


def transform_img(image, target_size=512):
    tform = transforms.Compose(
        [
            transforms.Resize(target_size),
            transforms.CenterCrop(target_size),
            transforms.ToTensor(),
        ]
    )
    image = tform(image)
    return 2.0 * image - 1.0

def rotate_tensor(tensor, angle):
    return transforms.functional.rotate(tensor, angle) 

def latents_to_imgs(pipe, latents):
    x = pipe.decode_image(latents)
    x = pipe.torch_to_numpy(x)
    x = pipe.numpy_to_pil(x)
    return x


# for one prompt to multiple images
def measure_similarity(images, prompt, model, clip_preprocess, tokenizer, device):
    with torch.no_grad():
        img_batch = [clip_preprocess(i).unsqueeze(0) for i in images]
        img_batch = torch.concatenate(img_batch).to(device)
        image_features = model.encode_image(img_batch)

        text = tokenizer([prompt]).to(device)
        text_features = model.encode_text(text)
        
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        
        return (image_features @ text_features.T).mean(-1)


def image_distortion(img1, img2, seed, 
                     r_degree = None, 
                     jpeg_ratio = None, 
                     crop_scale = None, 
                     crop_ratio = None, 
                     gaussian_blur_r = None, 
                     gaussian_std = None, 
                     brightness_factor = None, 
                     run_name = None):
    if r_degree is not None:
        if img1 is not None:
            img1 = transforms.RandomRotation((r_degree, r_degree))(img1)
        img2 = transforms.RandomRotation((r_degree, r_degree))(img2)

    if jpeg_ratio is not None:
        if img1 is not None:
            buf = io.BytesIO()
            img1.save(buf, format='JPEG', quality=jpeg_ratio)
            img1 = Image.open(buf)
        buf2 = io.BytesIO()
        img2.save(buf2, format='JPEG', quality=jpeg_ratio)
        img2 = Image.open(buf2)

    if crop_scale is not None and crop_ratio is not None:
        if img1 is not None:
            set_random_seed(seed)
            img1 = transforms.RandomResizedCrop(img1.size, scale=(crop_scale, crop_scale), ratio=(crop_ratio, crop_ratio))(img1)
        set_random_seed(seed)
        img2 = transforms.RandomResizedCrop(img2.size, scale=(crop_scale, crop_scale), ratio=(crop_ratio, crop_ratio))(img2)
        
    if gaussian_blur_r is not None:
        if img1 is not None:
            img1.filter(ImageFilter.GaussianBlur(radius=gaussian_blur_r))
        img2 = img2.filter(ImageFilter.GaussianBlur(radius=gaussian_blur_r))

    if gaussian_std is not None:
        img_shape = np.array(img1).shape
        g_noise = np.random.normal(0, gaussian_std, img_shape) * 255
        g_noise = g_noise.astype(np.uint8)
        if img1 is not None:
            img1 = Image.fromarray(np.clip(np.array(img1) + g_noise, 0, 255))
        img2 = Image.fromarray(np.clip(np.array(img2) + g_noise, 0, 255))

    if brightness_factor is not None:
        if img1 is not None:
            img1 = transforms.ColorJitter(brightness=brightness_factor)(img1)
        img2 = transforms.ColorJitter(brightness=brightness_factor)(img2)

    return [img1, img2]


def partition_list(lst, batch_size):
    return [lst[i:i+batch_size] for i in range(0, len(lst), batch_size)]

def get_dataset(dataset):
    if 'laion' in dataset:
        dataset = load_dataset(dataset)['train']
        prompt_key = 'TEXT'
    elif 'coco' in dataset:
        with open('fid_outputs/coco/meta_data.json') as f:
            dataset = json.load(f)
            dataset = dataset['annotations']
            prompt_key = 'caption'
    else:
        dataset = load_dataset(dataset)['test']
        prompt_key = 'Prompt'

    return dataset, prompt_key

def angle_between(v1, v2):
    """
    Calculate the angle in degrees between two vectors using cosine similarity.
    
    Args:
        v1, v2: Input vectors
        
    Returns:
        Angle in degrees
    """
    # Flatten and normalize vectors
    v1_flat = v1.flatten()
    v2_flat = v2.flatten()
    v1_norm = v1_flat / torch.norm(v1_flat)
    v2_norm = v2_flat / torch.norm(v2_flat)
    
    # Calculate cosine similarity
    sim = torch.dot(v1_norm, v2_norm)
    
    # Convert to angle in degrees
    angle = math.acos(min(max(sim.item(), -1.0), 1.0)) * (180 / math.pi)
    
    return angle


def generate_caption(image, processor, model, do_sample=False, device='cuda'):
    if isinstance(image, str):
        raw_image = Image.open(image).convert('RGB')
    elif isinstance(image, Image.Image):
        raw_image = image.convert('RGB')
    else:
        raise ValueError("Image must be either a file path or a PIL Image object")
    
    inputs = processor(raw_image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(**inputs)
    return processor.decode(out[0], skip_special_tokens=True)

import hashlib

def deterministic_hash(bits_tuple):
    return int(hashlib.sha256(str(bits_tuple).encode()).hexdigest(), 16) % (2**32)

def simhash(v, k, b, seed):
    keys = []
    set_random_seed(seed)
    for j in range(k): 
        bits = [0] * b
        for i in range(b): 
            r_i = torch.randn_like(v)
            bits[i] = 1 if torch.dot(r_i, v) > 0 else 0
            bits[i] = (bits[i] + i + j * 1e4)
        hash_value = deterministic_hash(tuple(bits))
        keys.append(hash_value)
    return keys

def generate_initial_noise(embedding, k, b, seed, device):
    """
    Generates initial noise using improved simhash approach.
    
    Args:
        embedding: Input embedding vector
        k: Number of patches
        b: Number of bits per hash
        seed: Random seed
        device: Device to place tensors on
        
    Returns:
        Noise tensor with shape [1, 4, 64, 64]
    """
    # Normalize embedding
    embedding = embedding / torch.norm(embedding)
    
    # Calculate patch grid dimensions
    patch_per_side = int(math.ceil(math.sqrt(k)))
    
    # Generate hash keys for the embedding
    keys = simhash(embedding, k, b, seed)
    
    # Create empty noise tensor
    initial_noise = torch.zeros(1, 4, 64, 64, device=device)
    
    # Calculate patch dimensions
    patch_height = 64 // patch_per_side
    patch_width = 64 // patch_per_side
    
    # Fill noise tensor with random patches based on hash keys
    patch_count = 0
    hash_mapping = {}  
    
    for i in range(patch_per_side):
        for j in range(patch_per_side):
            if patch_count >= k:
                break
                
            # Get hash key for this patch
            key = keys[patch_count]
            hash_mapping[patch_count] = key
            
            # Set random seed based on hash key
            set_random_seed(key)
            
            # Calculate patch coordinates
            y_start = i * patch_height
            x_start = j * patch_width
            y_end = min(y_start + patch_height, 64)
            x_end = min(x_start + patch_width, 64)
            
            # Generate random noise for this patch
            initial_noise[:, :, y_start:y_end, x_start:x_end] = torch.randn(
                (1, 4, y_end - y_start, x_end - x_start), 
                device=device
            )
            
            patch_count += 1
    
    return initial_noise

def calculate_patch_l2(noise1, noise2, k):
    """
    Calculate L2 distances patch by patch. Returns a list of L2 values for the first k patches.
    """
    l2_list = []
    patch_per_side_h = int(math.ceil(math.sqrt(k)))
    patch_per_side_w = int(math.ceil(k / patch_per_side_h))
    patch_height = 64 // patch_per_side_h
    patch_width = 64 // patch_per_side_w
    patch_count = 0
    for i in range(patch_per_side_h):
        for j in range(patch_per_side_w):
            if patch_count >= k:
                break
            y_start = i * patch_height
            x_start = j * patch_width
            y_end = min(y_start + patch_height, 64)
            x_end = min(x_start + patch_width, 64)
            patch1 = noise1[:, :, y_start:y_end, x_start:x_end]
            patch2 = noise2[:, :, y_start:y_end, x_start:x_end]
            l2_val = torch.norm(patch1 - patch2).item()
            l2_list.append(l2_val)
            patch_count += 1
    return l2_list


def is_watermarked(l2_list, tau=2.3, m_match=12):
    """
    Decision rule of Algorithm 2: count the patches closer than tau and compare the count to m_match.
    Returns (decision, number of matching patches).
    """
    matches = sum(1 for l2 in l2_list if l2 < tau)
    return matches >= m_match, matches


def create_embedding_pool(dataset, sentence_model, device, num_samples=500):
    """
    Creates a pool of embeddings from dataset prompts
    """
    embeddings = []
    prompts = []
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    for idx in tqdm(indices, desc="Generating embedding pool"):
        prompt = dataset[idx]['Prompt']
        embed = sentence_model.encode(prompt, convert_to_tensor=True).to(device)
        embed = embed / torch.norm(embed)
        
        embeddings.append(embed)
        prompts.append(prompt)
    
    return embeddings, prompts, indices

def calculate_angle_matrix(embeddings):
    """
    Calculates the angle between all pairs of embeddings
    """
    n = len(embeddings)
    angle_matrix = torch.zeros((n, n))
    
    for i in tqdm(range(n), desc="Calculating angle matrix"):
        for j in range(i+1, n): 
            angle = angle_between(embeddings[i], embeddings[j])
            angle_matrix[i, j] = angle
            angle_matrix[j, i] = angle  
    
    return angle_matrix

def select_angle_spanning_pairs(angle_matrix, num_bins=10, pairs_per_bin=3):
    """
    Selects pairs of embeddings that span the range of angles from 0 to 90 degrees
    """
    angle_bins = np.linspace(0, 90, num_bins+1)
    selected_pairs = []
    
    for bin_idx in range(num_bins):
        min_angle = angle_bins[bin_idx]
        max_angle = angle_bins[bin_idx+1]
        
        # Find pairs with angles in this bin
        bin_pairs = []
        rows, cols = torch.where((angle_matrix >= min_angle) & (angle_matrix < max_angle))
        
        for r, c in zip(rows.tolist(), cols.tolist()):
            if r < c:  # Avoid duplicates (we only need upper triangle)
                bin_pairs.append((r, c, angle_matrix[r, c].item()))
        
        # If we have enough pairs in this bin, randomly select some
        if bin_pairs:
            selected_from_bin = random.sample(bin_pairs, min(pairs_per_bin, len(bin_pairs)))
            selected_pairs.extend(selected_from_bin)
            print(f"Selected {len(selected_from_bin)} pairs for angle bin {min_angle:.1f}-{max_angle:.1f}°")
        else:
            print(f"No pairs found for angle bin {min_angle:.1f}-{max_angle:.1f}°")
        
    return selected_pairs

def analyze_angle_results(results, tau_values=np.arange(0, 10.1, 0.1)):
    """
    Analyzes results grouped by angle
    """
    # Group results by angle
    angle_groups = {}
    for result in results:
        angle = round(result['angle'])  # Round to nearest degree for binning
        if angle not in angle_groups:
            angle_groups[angle] = []
        angle_groups[angle].append(result)
    
    # For each tau, calculate detection statistics per angle
    tau_analysis = []
    for tau in tau_values:
        angle_stats = []
        for angle in sorted(angle_groups.keys()):
            wm_detections = []
            random_detections = []
            
            for result in angle_groups[angle]:
                wm_matches = sum(l2 < tau for l2 in result['wm_l2'])
                random_matches = sum(l2 < tau for l2 in result['random_l2'])
                
                wm_detections.append(wm_matches)
                random_detections.append(random_matches)
            
            angle_stats.append({
                'angle': angle,
                'wm_matches_avg': np.mean(wm_detections),
                'random_matches_avg': np.mean(random_detections),
                'wm_matches_std': np.std(wm_detections),
                'random_matches_std': np.std(random_detections),
                'sample_count': len(wm_detections)
            })
        
        tau_analysis.append({
            'tau': tau,
            'angle_stats': angle_stats
        })
    
    return tau_analysis

def plot_angle_analysis(tau_analysis, k, b, output_dir):
    """
    Creates visualization of angle analysis results
    """
    # Find best tau
    best_tau = None
    best_threshold = None
    best_accuracy = 0
    
    for tau_data in tau_analysis:
        tau = tau_data['tau']
        for threshold in range(0, k+1):
            correct = 0
            total = 0
            
            for angle_stat in tau_data['angle_stats']:
                # True positives (watermarked detected as watermarked)
                tp_prob = (angle_stat['wm_matches_avg'] >= threshold)
                # True negatives (random detected as random)
                tn_prob = (angle_stat['random_matches_avg'] < threshold)
                
                correct += tp_prob + tn_prob
                total += 2  # 2 predictions per angle (wm and random)
            
            accuracy = correct / total
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_tau = tau
                best_threshold = threshold
    
    # Plot results for best tau
    best_tau_data = next(t for t in tau_analysis if t['tau'] == best_tau)
    
    angles = [stat['angle'] for stat in best_tau_data['angle_stats']]
    wm_matches = [stat['wm_matches_avg'] for stat in best_tau_data['angle_stats']]
    wm_std = [stat['wm_matches_std'] for stat in best_tau_data['angle_stats']]
    random_matches = [stat['random_matches_avg'] for stat in best_tau_data['angle_stats']]
    random_std = [stat['random_matches_std'] for stat in best_tau_data['angle_stats']]
    
    plt.figure(figsize=(12, 8))
    plt.errorbar(angles, wm_matches, yerr=wm_std, label='Watermarked', marker='o')
    plt.errorbar(angles, random_matches, yerr=random_std, label='Random', marker='s')
    plt.axhline(y=best_threshold, color='r', linestyle='--', label=f'Threshold ({best_threshold})')
    
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Average matching patches')
    plt.title(f'Patch matches vs. Angle (k={k}, b={b}, tau={best_tau:.1f}, accuracy={best_accuracy:.4f})')
    plt.grid(True)
    plt.legend()
    plt.savefig(f"{output_dir}/angle_analysis_k{k}_b{b}_tau{best_tau:.1f}.png")
    plt.close()
    
    
    # Sort by angle
    angle_separation.sort(key=lambda x: x['angle'])
    
    # Plot separation heatmap
    plt.figure(figsize=(12, 6))
    angles = [s['angle'] for s in angle_separation]
    separation = [s['separation'] for s in angle_separation]
    
    plt.bar(angles, separation, color=['green' if s > 0 else 'red' for s in separation])
    plt.axhline(y=0, color='black', linestyle='-')
    plt.xlabel('Angle (degrees)')
    plt.ylabel('Separation (WM matches - Random matches)')
    plt.title(f'Watermark Detection Separation vs. Angle (k={k}, b={b}, tau={best_tau:.1f})')
    plt.grid(True)
    plt.savefig(f"{output_dir}/angle_separation_k{k}_b{b}_tau{best_tau:.1f}.png")
    plt.close()
    
    return best_tau, best_threshold, best_accuracy


def add_cat_to_image(watermarked_image, cat_image_path, output_path_before, output_path_after, save=False):
    # Open the cat image and ensure it has an alpha channel (RGBA)
    cat_image = Image.open(cat_image_path).convert("RGBA")
    
    # Determine a random scale factor to ensure the cat is big enough to be detected.
    # Here, the scale factor is chosen randomly between 0.3 and 0.6 relative to the watermarked image dimensions.
    scale_factor = random.uniform(0.3, 0.6)
    cat_size = (int(watermarked_image.width * scale_factor), int(watermarked_image.height * scale_factor))
    
    # Resize the cat image to the random size using high-quality resampling (LANCZOS)
    cat_image = cat_image.resize(cat_size, Image.Resampling.LANCZOS)
    
    # To ensure the entire cat image is visible on the watermarked image, calculate the maximum x and y coordinates.
    # The cat's top-left corner will be placed randomly within these boundaries.
    max_x = watermarked_image.width - cat_size[0]
    max_y = watermarked_image.height - cat_size[1]
    position = (random.randint(0, max_x), random.randint(0, max_y))
    
    # Optionally save the watermarked image before adding the cat
    if save:
        watermarked_image.save(output_path_before)
    
    # Paste the cat image onto the watermarked image at the random position using its alpha channel for transparency
    watermarked_image.paste(cat_image, position, cat_image)
    
    # Optionally save the final image after adding the cat
    if save:
        watermarked_image.save(output_path_after)
    
    return watermarked_image, position, cat_size

def get_cat_patches_mask(k):
    patch_per_side = int(math.sqrt(k))
    patch_size = 64 // patch_per_side
    img_size = 512
    cat_img_size = img_size // 3
    cat_pos = (img_size - cat_img_size) // 2
    noise_scale = img_size / 64
    noise_x_start = cat_pos / noise_scale
    noise_y_start = cat_pos / noise_scale
    noise_x_end = (cat_pos + cat_img_size) / noise_scale
    noise_y_end = (cat_pos + cat_img_size) / noise_scale
    x_start_patch = int(noise_x_start // patch_size)
    y_start_patch = int(noise_y_start // patch_size)
    x_end_patch = int((noise_x_end - 1e-9) // patch_size)
    y_end_patch = int((noise_y_end - 1e-9) // patch_size)
    mask = np.zeros((patch_per_side, patch_per_side), dtype=bool)
    for i in range(y_start_patch, y_end_patch + 1):
        for j in range(x_start_patch, x_end_patch + 1):
            if 0 <= i < patch_per_side and 0 <= j < patch_per_side:
                mask[i, j] = True
    return mask

def generate_noise_from_reconstructed(recon_noise, k, b, seed, device, refinement_steps=1, extra_random_trials=500):
    """
    For each patch:
      1. Brute-force over all 2^b candidate bit combinations to match the original hash.
      2. Generate noise using the same approach as in the original function.
    
    Args:
        recon_noise: The target noise tensor to match
        k: Number of patches
        b: Number of bits per hash
        seed: Random seed
        device: Device to place tensors on
        refinement_steps: Not used in this implementation
        extra_random_trials: Not used in this implementation
        
    Returns:
        Reconstructed noise tensor with shape [1, 4, 64, 64]
    """
    patch_per_side = int(math.ceil(math.sqrt(k)))
    patch_size = 64 // patch_per_side
    new_noise = torch.zeros(1, 4, 64, 64, device=device)
    
    # Function to match the original hash calculation
    def calculate_hash(bits):
        return deterministic_hash(tuple(bits))
    
    for patch_idx in range(k):
        # Calculate patch grid coordinates
        i = patch_idx // patch_per_side
        j = patch_idx % patch_per_side
        
        # Calculate patch boundaries
        y_start = i * patch_size
        x_start = j * patch_size
        y_end = min(y_start + patch_size, 64)
        x_end = min(x_start + patch_size, 64)
        
        # Extract the target patch from the reconstructed noise
        target_patch = recon_noise[:, :, y_start:y_end, x_start:x_end]
        
        best_candidate = None
        best_distance = float('inf')
        best_key = None

        # Brute force over all possible bit combinations
        for candidate in range(2**b):
            # Convert candidate number to binary bits
            candidate_bits = [(candidate >> bit) & 1 for bit in range(b)]
            
            # Apply the same transformation as in the original simhash function
            transformed_bits = [(bit + i + patch_idx * 1e4) for i, bit in enumerate(candidate_bits)]
            
            # Calculate the hash exactly as in the original code
            key = calculate_hash(tuple(transformed_bits))
            
            # Set random seed based on the key
            set_random_seed(key)
            
            # Generate the candidate patch using the same approach as the original
            candidate_patch = torch.randn((1, 4, y_end - y_start, x_end - x_start), device=device)
            
            # Calculate the distance between the candidate and target patches
            distance = torch.norm(candidate_patch - target_patch).item()
            
            # Update best candidate if this one is better
            if distance < best_distance:
                best_distance = distance
                best_candidate = candidate_patch.clone()
                best_key = key
        
        # Place the best candidate in the new noise tensor
        new_noise[:, :, y_start:y_end, x_start:x_end] = best_candidate
        
    
    return new_noise