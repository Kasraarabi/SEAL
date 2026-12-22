"""
Watermark verification for a single image (Algorithm 2 in the paper), with an optional patch-level tampering map.

    python detect.py --image outputs/watermarked_k1024_b7_0.png
    python detect.py --image outputs/watermarked_k1024_b7_0.png --spatial

Run it on the same device type (CPU or CUDA) that generated the image. The patches come from seeded
torch.randn calls, and CPU and CUDA generators return different values for the same seed.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from utils import (calculate_patch_l2, generate_caption, generate_initial_noise,
                   generate_noise_from_reconstructed, is_watermarked, transform_img)


def invert_image(image, pipe, device, num_inference_steps=50):
    """DDIM inversion with an empty prompt. Returns the estimated initial noise."""
    tensor = transform_img(image).unsqueeze(0).to(device, dtype=pipe.vae.dtype)
    latents = pipe.get_image_latents(tensor, sample=False)
    return pipe.forward_diffusion(
        latents=latents,
        text_embeddings=pipe.get_text_embedding(''),
        guidance_scale=1,
        num_inference_steps=num_inference_steps,
    )


def semantic_patch_l2(inverted_noise, caption, sentence_model, k, b, seed, device):
    """Patch distances between the inverted noise and the noise derived from the image caption."""
    embedding = sentence_model.encode(caption, convert_to_tensor=True).to(device)
    expected_noise = generate_initial_noise(embedding, k, b, seed, device).to(dtype=inverted_noise.dtype)
    return calculate_patch_l2(inverted_noise, expected_noise, k)


def spatial_patch_l2(inverted_noise, k, b, seed, device):
    """Patch distances to the closest of the 2^b valid patches. Does not depend on the caption."""
    closest = generate_noise_from_reconstructed(inverted_noise, k, b, seed, device).to(dtype=inverted_noise.dtype)
    return calculate_patch_l2(inverted_noise, closest, k)


def main():
    parser = argparse.ArgumentParser(description='Verify the SEAL watermark in an image')
    parser.add_argument('--image', required=True)
    parser.add_argument('--k', type=int, default=1024, help='number of patches')
    parser.add_argument('--b', type=int, default=7, help='bits per patch')
    parser.add_argument('--seed', type=int, default=42, help='SimHash seed used at generation')
    parser.add_argument('--tau', type=float, default=2.3, help='patch distance threshold')
    parser.add_argument('--m_match', type=int, default=12, help='matching patches needed to declare a watermark')
    parser.add_argument('--spatial', action='store_true', help='also save the patch map of the spatial test')
    parser.add_argument('--output_dir', default='outputs')
    parser.add_argument('--model_id', default='sd2-community/stable-diffusion-2-1-base')
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    from transformers import Blip2ForConditionalGeneration, Blip2Processor
    from inverse_stable_diffusion import InversableStableDiffusionPipeline

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device == 'cuda' else torch.float32
    cap_dtype = torch.float16 if device == 'cuda' else torch.bfloat16
    image = Image.open(args.image).convert('RGB')

    cap_processor = Blip2Processor.from_pretrained('Salesforce/blip2-flan-t5-xl')
    cap_model = Blip2ForConditionalGeneration.from_pretrained('Salesforce/blip2-flan-t5-xl', torch_dtype=cap_dtype).to(device)
    caption = generate_caption(image, cap_processor, cap_model, device=device)
    del cap_model
    pipe = InversableStableDiffusionPipeline.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    sentence_model = SentenceTransformer('kasraarabi/finetuned-caption-embedding').to(device)

    inverted_noise = invert_image(image, pipe, device)
    l2 = semantic_patch_l2(inverted_noise, caption, sentence_model, args.k, args.b, args.seed, device)
    detected, matches = is_watermarked(l2, args.tau, args.m_match)
    print(f'caption: {caption}')
    print(f'patches closer than tau={args.tau}: {matches}/{args.k} (need {args.m_match})')
    print(f'watermarked: {detected}')

    if args.spatial:
        import matplotlib.pyplot as plt
        side = int(np.ceil(np.sqrt(args.k)))
        patch_map = np.array(spatial_patch_l2(inverted_noise, args.k, args.b, args.seed, device)).reshape(side, side)
        os.makedirs(args.output_dir, exist_ok=True)
        stem = os.path.join(args.output_dir, os.path.splitext(os.path.basename(args.image))[0] + '_spatial')
        np.save(stem + '.npy', patch_map)
        plt.imshow(patch_map)
        plt.colorbar(label='distance to closest valid patch')
        plt.savefig(stem + '.png', bbox_inches='tight')
        valid = int((patch_map < args.tau).sum())
        print(f'patches that match any valid SEAL patch: {valid}/{args.k} (caption not used, m_match does not apply)')
        print(f'spatial map saved to {stem}.png (a contiguous high-distance region suggests a local edit)')


if __name__ == '__main__':
    main()
