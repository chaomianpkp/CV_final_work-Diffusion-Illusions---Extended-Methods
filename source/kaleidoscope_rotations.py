"""
Kaleidoscope Rotation Module - Extended rotation overlays with arbitrary angles

This module extends the rotation overlay functionality to support:
- Arbitrary rotation angles (45°, 30°, 10°, etc.)
- Multi-angle rotation sequences for storytelling
- Flexible rotation combinations
"""

import torch
import torch.nn.functional as F
import numpy as np
import math


def rotate_image(image: torch.Tensor, angle_degrees: float, interpolation: str = 'bilinear') -> torch.Tensor:
    """
    Rotate an image by an arbitrary angle (in degrees).
    
    Args:
        image: Tensor of shape (C, H, W)
        angle_degrees: Rotation angle in degrees (positive = counterclockwise)
        interpolation: 'bilinear' or 'nearest'
    
    Returns:
        Rotated image tensor of shape (C, H, W)
    """
    angle_rad = math.radians(angle_degrees)
    
    # Get image dimensions
    C, H, W = image.shape
    image = image.unsqueeze(0)  # Add batch dimension: (1, C, H, W)
    
    # Create rotation matrix
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    
    # Rotation matrix for 2D rotation
    # PyTorch expects theta in the format: [[cos, sin], [-sin, cos]]
    theta = torch.tensor([[cos_a, -sin_a, 0],
                          [sin_a, cos_a, 0]], 
                         dtype=torch.float32, 
                         device=image.device).unsqueeze(0)
    
    # Create grid
    grid = F.affine_grid(theta, image.size(), align_corners=False)
    
    # Apply rotation
    mode = 'bilinear' if interpolation == 'bilinear' else 'nearest'
    rotated = F.grid_sample(image, grid, mode=mode, padding_mode='border', align_corners=False)
    
    return rotated.squeeze(0)  # Remove batch dimension: (C, H, W)


def create_rotation_sequence(base_image_func, angles_degrees: list, brightness: float = 3.0):
    """
    Create a sequence of rotated images for kaleidoscope effect.
    
    Args:
        base_image_func: Function that returns a base image tensor (C, H, W)
        angles_degrees: List of rotation angles in degrees
        brightness: Brightness multiplier for overlay simulation
    
    Returns:
        List of lambda functions, each returning a rotated image
    """
    learnable_images = []
    
    for angle in angles_degrees:
        # Use default arguments to capture values in closure
        def make_rotated_image(rot_angle=angle):
            def rotated():
                base = base_image_func()
                rotated_img = rotate_image(base, rot_angle)
                return rotated_img
            return rotated
        
        learnable_images.append(make_rotated_image())
    
    return learnable_images


def create_multilayer_rotation_sequence(
    bottom_image_func, 
    top_image_func, 
    angles_degrees: list, 
    brightness: float = 3.0,
    clean_mode: bool = True
):
    """
    Create rotation overlays with arbitrary angles (extended from rotation_overlays).
    
    Args:
        bottom_image_func: Function that returns bottom layer image (C, H, W)
        top_image_func: Function that returns top layer image (C, H, W)
        angles_degrees: List of rotation angles in degrees for top layer
        brightness: Brightness multiplier
        clean_mode: If True, use clean overlay simulation
    
    Returns:
        List of lambda functions for each rotation angle
    """
    def simulate_overlay(bottom, top, bright=brightness, clean=clean_mode):
        """Simulate physical overlay of two printed images."""
        if clean:
            exp = 1.0
            brightness_val = bright
            black = 0.0
        else:
            exp = np.random.uniform(0.5, 1.0)
            brightness_val = np.random.uniform(1.0, 5.0)
            black = np.random.uniform(0.0, 0.5)
            bottom = bottom * (1 - black) + torch.zeros_like(bottom) * black
            top = top * (1 - black) + torch.zeros_like(top) * black
        
        return (bottom ** exp * top ** exp * brightness_val).clamp(0, 99).tanh()
    
    learnable_images = []
    
    for i, angle in enumerate(angles_degrees):
        # Use default arguments to capture values in closure
        def make_rotated_overlay(rot_angle=angle):
            def rotated_overlay():
                bottom = bottom_image_func()
                top = top_image_func()
                rotated_top = rotate_image(top, rot_angle)
                return simulate_overlay(bottom, rotated_top)
            return rotated_overlay
        
        learnable_images.append(make_rotated_overlay())
    
    return learnable_images


def create_storytelling_sequence(
    base_image_func,
    story_angles: list,
    transitions: list = None,
    brightness: float = 3.0
):
    """
    Create a storytelling sequence with progressive rotations.
    
    Args:
        base_image_func: Function returning base image
        story_angles: List of angles representing story progression
        transitions: Optional list of transition functions between angles
        brightness: Brightness multiplier
    
    Returns:
        List of lambda functions representing story frames
    """
    if transitions is None:
        transitions = [None] * len(story_angles)
    
    learnable_images = []
    for angle in story_angles:
        def make_story_frame(base_func=base_image_func, frame_angle=angle, bright=brightness):
            def story_frame():
                base = base_func()
                rotated = rotate_image(base, frame_angle)
                return rotated
            return story_frame
        
        learnable_images.append(make_story_frame())
    
    return learnable_images


def create_symmetric_kaleidoscope(base_image_func, num_symmetries: int = 8):
    """
    Create a symmetric kaleidoscope pattern with N-fold symmetry.
    
    Args:
        base_image_func: Function returning base image
        num_symmetries: Number of symmetric sections (e.g., 8 = 45° increments)
    
    Returns:
        List of lambda functions for each symmetry section
    """
    angle_step = 360.0 / num_symmetries
    angles = [i * angle_step for i in range(num_symmetries)]
    
    return create_rotation_sequence(base_image_func, angles)

