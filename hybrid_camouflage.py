"""
Hybrid and Camouflage Images - Diffusion Illusions Extension

This script implements two types of visual cognitive illusions:

1. Hybrid Images (混合图像):
   - Combines high-frequency details from one image with low-frequency structure from another
   - Creates images that reveal different content when viewed from different distances
   - Based on: Oliva, Aude, et al. "Hybrid images." ACM TOG 2006

2. Camouflage Images (伪装图像):
   - Hides an element (e.g., lion's head) into another image (e.g., cliff) through 
     color, shape, and spatial arrangement transformations
   - Based on: Chu, Hung-Kuo, et al. "Camouflage images." ACM TOG 2010

Original codebase: https://github.com/RyannDaGreat/Diffusion-Illusions
"""

import numpy as np
import rp
import torch
import torch.nn as nn
import torch.nn.functional as F
import source.stable_diffusion as sd
from easydict import EasyDict
from source.learnable_textures import LearnableImageFourier
from source.stable_diffusion_labels import NegativeLabel
from source.bilateral_blur import BilateralProxyBlur
from itertools import chain
import time
from pathlib import Path


def low_pass_filter(image, sigma=5, kernel_size=5):
    """
    Apply Gaussian low-pass filter to extract low-frequency information.
    
    Args:
        image: torch.Tensor in CHW format (3, H, W)
        sigma: Gaussian kernel standard deviation
        kernel_size: Size of the Gaussian kernel
    
    Returns:
        Low-pass filtered image (CHW format)
    """
    # Create Gaussian kernel using rp.gaussian_kernel (same as bilateral_blur.py)
    try:
        kernel = rp.gaussian_kernel(size=kernel_size, sigma=sigma, dim=2)
        kernel = torch.tensor(kernel, dtype=image.dtype, device=image.device)
    except:
        # Fallback: create simple Gaussian kernel
        kernel = torch.ones(kernel_size, kernel_size, dtype=image.dtype, device=image.device)
        kernel = kernel / kernel.sum()
    
    # Apply convolution to each channel
    low_freq = torch.zeros_like(image)
    for c in range(image.shape[0]):
        channel = image[c:c+1].unsqueeze(0)  # (1, 1, H, W)
        kernel_expanded = kernel.view(1, 1, kernel_size, kernel_size)
        low_freq[c:c+1] = F.conv2d(channel, kernel_expanded, padding=kernel_size//2).squeeze()
    
    return low_freq


def high_pass_filter(image, sigma=5, kernel_size=5):
    """
    Extract high-frequency information by subtracting low-pass filtered image.
    
    Args:
        image: torch.Tensor in CHW format (3, H, W)
        sigma: Gaussian kernel standard deviation for low-pass filter
        kernel_size: Size of the Gaussian kernel
    
    Returns:
        High-pass filtered image (CHW format)
    """
    low_freq = low_pass_filter(image, sigma, kernel_size)
    high_freq = image - low_freq
    return high_freq


def create_hybrid_image(image_a, image_b, alpha=0.5, sigma=5, kernel_size=5):
    """
    Create a hybrid image by combining:
    - High-frequency details from image_a
    - Low-frequency structure from image_b
    
    Args:
        image_a: Source for high-frequency details (CHW)
        image_b: Source for low-frequency structure (CHW)
        alpha: Blend factor (0.0 = full image_b, 1.0 = full image_a)
        sigma: Gaussian blur parameter
        kernel_size: Kernel size for filtering
    
    Returns:
        Hybrid image (CHW format)
    """
    # Extract frequency components
    high_freq_a = high_pass_filter(image_a, sigma, kernel_size)
    low_freq_b = low_pass_filter(image_b, sigma, kernel_size)
    
    # Combine: low_freq from B + high_freq from A
    hybrid = low_freq_b + alpha * high_freq_a
    
    return hybrid


def main_hybrid_images():
    """Generate hybrid images using diffusion model."""
    
    print("=" * 60)
    print("Hybrid Images - Combining High and Low Frequencies")
    print("=" * 60)
    print()
    
    # Configuration
    print("Loading example prompts...")
    example_prompts = rp.load_yaml_file('source/example_prompts.yaml')
    print('Available example prompts:', ', '.join(example_prompts))
    print()
    
    # Prompts for hybrid images
    # prompt_high: Source for high-frequency details (viewed up close)
    # prompt_low: Source for low-frequency structure (viewed from distance)
    prompt_high, prompt_low = rp.gather(
        example_prompts, 
        'miku pyramids'.split()
    )
    
    # Alternative examples:
    # 'pencil_giraffe_head pencil_penguin' - creates hybrid animals
    # 'victorial_dress victorial_dress' - creates dual-view dress
    
    negative_prompt = ''
    
    print('Negative prompt:', repr(negative_prompt))
    print()
    print('Chosen prompts:')
    print('    prompt_high (close-up detail) =', repr(prompt_high))
    print('    prompt_low (distant structure) =', repr(prompt_low))
    print()
    
    # Load model
    print("Loading Stable Diffusion model...")
    model_name = "CompVis/stable-diffusion-v1-4"
    gpu = 'cuda:0'
    
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, using CPU (will be very slow!)")
        gpu = 'cpu'
    else:
        if gpu.startswith('cuda:'):
            gpu_index = int(gpu.split(':')[1])
            gpu_name = torch.cuda.get_device_name(gpu_index)
            print(f"Using GPU{gpu_index}: {gpu_name}")
    
    s = sd.StableDiffusion(gpu, model_name)
    device = s.device
    print("Model loaded successfully!")
    print()
    
    # Create labels
    label_high = NegativeLabel(prompt_high, negative_prompt)
    label_low = NegativeLabel(prompt_low, negative_prompt)
    
    # Initialize learnable images
    print("Initializing learnable images...")
    SIZE = 256  # Can be increased to 512 for higher quality (requires more VRAM)
    
    learnable_image_maker = lambda: LearnableImageFourier(
        height=SIZE, width=SIZE, hidden_dim=256, num_features=128
    ).to(device)
    
    image_high = learnable_image_maker()
    image_low = learnable_image_maker()
    
    # Create hybrid image function
    # Using bilateral blur for better edge-preserving low-pass filtering
    sigma = 5
    bilateral_blur_low = BilateralProxyBlur(
        image_low(), 
        kernel_size=5, 
        tolerance=0.08, 
        sigma=sigma, 
        iterations=10
    )
    
    def create_hybrid_with_bilateral():
        """Create hybrid using bilateral blur for low-pass."""
        high_freq = image_high()
        low_freq = bilateral_blur_low(image_low())
        # Extract high frequency from image_high
        high_freq_component = high_freq - bilateral_blur_low(high_freq)
        # Combine
        hybrid = low_freq + high_freq_component
        return hybrid
    
    learnable_image_high = lambda: image_high()
    learnable_image_low = lambda: image_low()
    learnable_image_hybrid = lambda: create_hybrid_with_bilateral()
    
    # Setup optimizer
    params = chain(image_high.parameters(), image_low.parameters())
    optim = torch.optim.SGD(params, lr=1e-4)
    
    # Labels and weights
    labels = [label_high, label_low]
    learnable_images = [learnable_image_high, learnable_image_low]
    weights = [1.0, 1.0]  # Equal weight for both prompts
    
    weights = rp.as_numpy_array(weights)
    weights = weights / weights.sum()
    weights = weights * len(weights)
    
    # Progress tracking
    ims = []
    
    def get_display_image():
        """Get tiled display of all images."""
        return rp.tiled_images(
            [
                rp.as_numpy_image(learnable_image_high()),
                rp.as_numpy_image(learnable_image_low()),
                rp.as_numpy_image(learnable_image_hybrid()),
            ],
            length=3,
            border_thickness=0,
        )
    
    # Training configuration
    NUM_ITER = 5000
    s.max_step = 990
    s.min_step = 10
    
    display_eta = rp.eta(NUM_ITER, title='Training: ')
    DISPLAY_INTERVAL = 200
    
    print('=' * 60)
    print('Starting training for Hybrid Images...')
    print(f'Display: [High-Freq Image | Low-Freq Image | Hybrid Result]')
    print(f'Total iterations: {NUM_ITER}')
    print('=' * 60)
    print()
    
    # Training loop
    try:
        for iter_num in range(NUM_ITER):
            display_eta(iter_num)
            
            # Train both images separately
            for label, learnable_image, weight in rp.random_batch(
                list(zip(labels, learnable_images, weights)), 
                batch_size=1
            ):
                img = learnable_image()
                img = img.clone(

                )
                pred = s.train_step(
                    label.embedding,
                    img[None],
                    noise_coef=0.1 * weight,
                    guidance_scale=60,
                )
            
            # Periodically update bilateral blur based on current low image
            if iter_num and iter_num % 500 == 0:
                bilateral_blur_low = BilateralProxyBlur(
                    image_low(), 
                    kernel_size=5, 
                    tolerance=0.08, 
                    sigma=sigma, 
                    iterations=10
                )
            
            # Display progress
            if not iter_num % DISPLAY_INTERVAL:
                im = get_display_image()
                ims.append(im)
                progress = f"[{iter_num}/{NUM_ITER}] ({iter_num*100/NUM_ITER:.1f}%)"
                print(f"\n{progress} - Displaying current state...")
                
                output_dir = Path("outputs/hybrid_camouflage")
                output_dir.mkdir(parents=True, exist_ok=True)
                intermediate_path = output_dir / f"hybrid_progress_{iter_num:05d}.png"
                rp.save_image(im, str(intermediate_path))
            
            optim.step()
            optim.zero_grad()
            
    except KeyboardInterrupt:
        print(f'\nInterrupted early at iteration {iter_num}')
        im = get_display_image()
        ims.append(im)
    
    # Save final results
    print()
    print('=' * 60)
    print('Training complete! Saving results...')
    print('=' * 60)
    
    output_dir = Path("outputs/hybrid_camouflage")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save individual images
    img_high = rp.as_numpy_image(learnable_image_high())
    rp.save_image(img_high, str(output_dir / "hybrid_high_freq.png"))
    print(f"Saved: {output_dir / 'hybrid_high_freq.png'}")
    
    img_low = rp.as_numpy_image(learnable_image_low())
    rp.save_image(img_low, str(output_dir / "hybrid_low_freq.png"))
    print(f"Saved: {output_dir / 'hybrid_low_freq.png'}")
    
    img_hybrid = rp.as_numpy_image(learnable_image_hybrid())
    rp.save_image(img_hybrid, str(output_dir / "hybrid_result.png"))
    print(f"Saved: {output_dir / 'hybrid_result.png'}")
    
    # Save final tiled image
    final_tiled = get_display_image()
    rp.save_image(final_tiled, str(output_dir / "hybrid_final_tiled.png"))
    print(f"Saved: {output_dir / 'hybrid_final_tiled.png'}")
    
    print()
    print('=' * 60)
    print('Hybrid images saved to:', output_dir.absolute())
    print('=' * 60)


def main_camouflage_images():
    """Generate camouflage images where one element is hidden in another (improved + stable backward)."""

    print("=" * 60)
    print("Camouflage Images - Hiding Elements in Plain Sight (Improved)")
    print("=" * 60)
    print()

    # Configuration
    print("Loading example prompts...")
    example_prompts = rp.load_yaml_file('source/example_prompts.yaml')
    print('Available example prompts:', ', '.join(example_prompts))
    print()

    # Prompts for camouflage
    prompt_background, prompt_element = rp.gather(
        example_prompts,
        'volcano darth_vader'.split()
    )

    negative_prompt = ''

    print('Negative prompt:', repr(negative_prompt))
    print()
    print('Chosen prompts:')
    print('    prompt_background =', repr(prompt_background))
    print('    prompt_element (hidden) =', repr(prompt_element))
    print()

    # Load model
    print("Loading Stable Diffusion model...")
    model_name = "CompVis/stable-diffusion-v1-4"
    gpu = 'cuda:0'

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, using CPU (will be very slow!)")
        gpu = 'cpu'
    else:
        if gpu.startswith('cuda:'):
            gpu_index = int(gpu.split(':')[1])
            gpu_name = torch.cuda.get_device_name(gpu_index)
            print(f"Using GPU{gpu_index}: {gpu_name}")

    s = sd.StableDiffusion(gpu, model_name)
    device = s.device
    print("Model loaded successfully!")
    print()

    # Create labels
    label_background = NegativeLabel(prompt_background, negative_prompt)
    label_element = NegativeLabel(prompt_element, negative_prompt)

    # Initialize learnable images
    print("Initializing learnable images...")
    SIZE = 256

    learnable_image_maker = lambda: LearnableImageFourier(
        height=SIZE, width=SIZE, hidden_dim=256, num_features=128
    ).to(device)

    image_background = learnable_image_maker()
    image_element = learnable_image_maker()
    image_mask = learnable_image_maker()  # learnable mask

    # Blur for extracting high-frequency from element (keeps more texture)
    bilateral_blur_hf = BilateralProxyBlur(
        image_background(),
        kernel_size=5,
        tolerance=0.08,
        sigma=3,
        iterations=4
    )

    def _smooth_mask(m: torch.Tensor) -> torch.Tensor:
        """
        Safe mask smoothing that DOES NOT depend on background graph.
        Uses avgpool on mask only (no coupling to image_background()).
        m: (1,H,W) in [0,1]
        """
        # (1,H,W) -> (1,1,H,W)
        x = m.unsqueeze(0)
        x = torch.nn.functional.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        return x.squeeze(0).clamp(0.0, 1.0)

    def _sigmoid_mask():
        """Single-channel learnable mask in [0,1], smoothed safely (no background coupling)."""
        m = image_mask()[0:1]        # (1,H,W)
        m = torch.sigmoid(m)         # (1,H,W)
        m = _smooth_mask(m)          # safe smoothing
        return m

    def _extract_high_freq(x, bg_for_blur):
        """
        High-frequency component: x - blur(x).
        bg_for_blur: Background image used to create bilateral blur weights.
        """
        # Create bilateral blur on-the-fly to avoid stale references
        # Use detached bg to compute weights (no gradient through blur weights)
        bg_detached = bg_for_blur.detach()
        blur_temp = BilateralProxyBlur(
            bg_detached,
            kernel_size=5,
            tolerance=0.08,
            sigma=3,
            iterations=4
        )
        return x - blur_temp(x)

    def create_camouflage():
        """
        Improved camouflage:
        - inject ONLY high-frequency texture of element into background
        - inject locally using learnable mask
        """
        bg = image_background()
        elem = image_element()

        elem_hi = _extract_high_freq(elem, bg)  # texture-like, pass bg for blur weights
        m = _sigmoid_mask()                      # (1,H,W)
        m3 = m.repeat(3, 1, 1)                   # (3,H,W)

        strength = 0.9
        camouflage = bg + (m3 * elem_hi * strength)
        camouflage = camouflage.clamp(0.0, 1.0)
        return camouflage

    learnable_image_background = lambda: image_background()
    learnable_image_element = lambda: image_element()
    learnable_image_camouflage = lambda: create_camouflage()
    learnable_image_mask = lambda: _sigmoid_mask().repeat(3, 1, 1)  # display only

    # Optimizer (include mask)
    params = chain(
        image_background.parameters(),
        image_element.parameters(),
        image_mask.parameters()
    )
    optim = torch.optim.SGD(params, lr=1e-4)

    # Train background, element, and final camouflage (key)
    labels = [label_background, label_element, label_background]
    learnable_images = [learnable_image_background, learnable_image_element, learnable_image_camouflage]
    weights = [1.2, 0.8, 2.0]

    weights = rp.as_numpy_array(weights)
    weights = weights / weights.sum()
    weights = weights * len(weights)

    ims = []

    def get_display_image():
        return rp.tiled_images(
            [
                rp.as_numpy_image(learnable_image_background()),
                rp.as_numpy_image(learnable_image_element()),
                rp.as_numpy_image(learnable_image_camouflage()),
                rp.as_numpy_image(learnable_image_mask()),
            ],
            length=4,
            border_thickness=0,
        )

    # Training configuration
    NUM_ITER = 5000
    s.max_step = 990
    s.min_step = 10

    display_eta = rp.eta(NUM_ITER, title='Training: ')
    DISPLAY_INTERVAL = 200

    print('=' * 60)
    print('Starting training for Camouflage Images (Improved)...')
    print(f'Display: [Background | Element | Camouflage Result | Mask]')
    print(f'Total iterations: {NUM_ITER}')
    print('=' * 60)
    print()

    try:
        for iter_num in range(NUM_ITER):
            display_eta(iter_num)

            # Clear gradients at the start of each iteration
            optim.zero_grad()

            # SD-driven updates (each train_step does backward inside)
            # IMPORTANT: train_step internally calls backward, so we need to handle gradients carefully
            for label, learnable_image, weight in rp.random_batch(
                list(zip(labels, learnable_images, weights)),
                batch_size=1
            ):
                # Get image - clone to avoid any potential inplace operations
                img = learnable_image()
                img = img.clone()  # Clone to break any inplace operation chain
                
                # train_step will call backward internally, modifying gradients
                _ = s.train_step(
                    label.embedding,
                    img[None],
                    noise_coef=0.1 * weight,
                    guidance_scale=25,
                )

            # Mask sparsity regularization - add as additional loss before optimizer step
            # But we can't use backward() here because train_step already called backward
            # Instead, we'll accumulate this in the next iteration or integrate it differently
            
            # Alternative: Add mask regularization to the camouflage training
            # We can include mask sparsity as part of the camouflage loss by adjusting weights
            # For now, we skip separate mask regularization to avoid gradient conflicts
            
            # Note: The bilateral_blur_hf is recreated inside _extract_high_freq,
            # so we don't need to update it manually here

            if not iter_num % DISPLAY_INTERVAL:
                im = get_display_image()
                ims.append(im)

                progress = f"[{iter_num}/{NUM_ITER}] ({iter_num*100/NUM_ITER:.1f}%)"
                print(f"\n{progress} - Displaying current state...")

                output_dir = Path("outputs/hybrid_camouflage")
                output_dir.mkdir(parents=True, exist_ok=True)
                intermediate_path = output_dir / f"camouflage_progress_{iter_num:05d}.png"
                rp.save_image(im, str(intermediate_path))

            optim.step()
            optim.zero_grad()

    except KeyboardInterrupt:
        print(f'\nInterrupted early at iteration {iter_num}')
        im = get_display_image()
        ims.append(im)

    # Save final
    output_dir = Path("outputs/hybrid_camouflage")
    output_dir.mkdir(parents=True, exist_ok=True)

    final_im = get_display_image()
    final_path = output_dir / "camouflage_final.png"
    rp.save_image(final_im, str(final_path))
    print(f"\nSaved final result to: {final_path}")

    try:
        gif_path = output_dir / "camouflage_training.gif"
        rp.save_gif(ims, str(gif_path), fps=10)
        print(f"Saved training GIF to: {gif_path}")
    except Exception as e:
        print(f"(GIF save skipped) {e}")




def main():
    """Main function - choose which illusion to generate."""
    
    print("=" * 70)
    print("Hybrid and Camouflage Images Generator")
    print("=" * 70)
    print()
    print("Select mode:")
    print("1. Hybrid Images (混合图像)")
    print("   - Combines high-freq details with low-freq structure")
    print("   - Different content visible at different viewing distances")
    print()
    print("2. Camouflage Images (伪装图像)")
    print("   - Hides an element into a background scene")
    print("   - Element blends naturally through color/shape transformation")
    print()
    
    choice = input("Enter choice (1 or 2, default=1): ").strip()
    
    if choice == '2':
        main_camouflage_images()
    else:
        main_hybrid_images()


if __name__ == "__main__":
    main()

