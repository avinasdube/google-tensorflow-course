"""
Basic convolution demo using the updated test image.

This file was updated to (1) explain the changes, (2) include clearer
comments for each step, and (3) fix the convolution implementation so it
works reliably with different image sources.

Behavior summary:
- Attempt to load a 2D grayscale test image from skimage.data.camera().
- If skimage is not available, fall back to a synthetic 256x256 gradient.
- Perform a 3x3 convolution (vertical edge detector) using an explicit
  nested loop with proper dtype handling and clamping.
- Display the original and transformed images using matplotlib.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# --- Image loading (robust with fallback) ---------------------------------
# The repository's image was changed from the original `ascent` image to
# the skimage `camera` test image. To make this file portable, try to
# import `skimage.data.camera`. If skimage isn't installed, produce a
# synthetic gradient image so the convolution still runs.
try:
    from skimage import data
    i = data.camera()  # 512x512 uint8 grayscale image
    image_source = 'skimage.data.camera'
except Exception:
    # Fallback: synthetic gradient (256x256)
    i = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
    image_source = 'synthetic gradient (fallback)'

# Ensure image is 2D grayscale. If a color image is present, convert it.
if hasattr(i, 'ndim') and i.ndim == 3:
    rgb = i[..., :3].astype(float)
    i = np.dot(rgb, [0.2989, 0.5870, 0.1140])
    i = np.clip(i, 0, 255).astype(np.uint8)

print(f'Loaded image from: {image_source}  shape={i.shape} dtype={i.dtype}')

# --- Display original -----------------------------------------------------
plt.figure(figsize=(5, 5))
plt.imshow(i, cmap='gray', vmin=0, vmax=255)
plt.title(f'Original image ({image_source})')
plt.axis('off')
plt.show()

# --- Prepare output image and kernel -------------------------------------
height, width = i.shape[:2]
# Use uint8 for final output; accumulate in float to avoid intermediate issues
i_transformed = np.zeros((height, width), dtype=np.uint8)

# Define a 3x3 kernel. This one detects vertical edges (similar to a Sobel X
# with different weights). You can swap kernels to try different effects.
kernel = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=float)

# If kernel sum != 0 and you want to preserve average brightness, set
# weight = 1.0 / kernel.sum(); many edge detectors have sum == 0.
weight = 1.0

# --- Convolution (explicit, clear indices) --------------------------------
# We skip the outer 1-pixel border for simplicity. For production code
# you'd handle borders via padding or use optimized libraries (scipy/ndimage).
for x in range(1, height - 1):
    for y in range(1, width - 1):
        acc = 0.0
        # kernel coordinates kr,kc iterate over -1,0,1 offsets
        for kr in range(-1, 2):
            for kc in range(-1, 2):
                pixel = float(i[x + kr, y + kc])
                k = kernel[kr + 1, kc + 1]
                acc += pixel * k
        acc *= weight
        # clamp to [0,255] and store as uint8
        if acc < 0:
            acc = 0
        elif acc > 255:
            acc = 255
        i_transformed[x, y] = np.uint8(acc)

# --- Display result -------------------------------------------------------
plt.figure(figsize=(5, 5))
plt.imshow(i_transformed, cmap='gray', vmin=0, vmax=255)
plt.title('Transformed image (3x3 convolution)')
plt.axis('off')
plt.show()



# Activities: Consider the following filter values and their impact on the image.

# 1. Using [-1,0,1,-2,0,2,-1,0,1]
# 2. Using [-1,-2,-1,0,0,0,1,2,1]
# 3. Also, try differently sized filters, such as 5x5 or 7x7.

# Activities implementation: apply the suggested filters, display, and save

def convolve2d(image, kernel):
    """Simple 2D convolution with edge padding.

    image: 2D ndarray (uint8 or float)
    kernel: 2D ndarray
    returns: 2D ndarray float (same shape as image)
    """
    ih, iw = image.shape
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode='edge')
    out = np.zeros((ih, iw), dtype=float)
    for r in range(ih):
        for c in range(iw):
            region = padded[r:r+kh, c:c+kw].astype(float)
            out[r, c] = np.sum(region * kernel)
    return out


def gaussian_kernel(size, sigma=1.0):
    ax = np.arange(-size//2 + 1., size//2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
    return kernel / np.sum(kernel)


def apply_and_save(kernel, name, normalize=False):
    k = np.array(kernel, dtype=float)
    if normalize and np.sum(k) != 0:
        k = k / np.sum(k)
    conv = convolve2d(i, k)
    # If kernel sums to zero (edge detectors), results will be centered around 0
    # For visualization we clamp to [0,255] then convert to uint8.
    conv_clamped = np.clip(conv, 0, 255).astype(np.uint8)
    out_path = os.path.join(os.path.dirname(__file__), f'basic_convolution_{name}.png')
    plt.figure(figsize=(5, 5))
    plt.imshow(conv_clamped, cmap='gray', vmin=0, vmax=255)
    plt.title(name)
    plt.axis('off')
    plt.savefig(out_path, bbox_inches='tight')
    plt.show()
    print(f'Saved: {out_path}  kernel_shape={k.shape} sum={k.sum():.4f}')


# Activity 1: Sobel-like horizontal filter [-1,0,1,-2,0,2,-1,0,1]
sobel_x = [[-1, 0, 1],
           [-2, 0, 2],
           [-1, 0, 1]]
apply_and_save(sobel_x, 'activity1_sobel_x', normalize=False)

# Activity 2: Vertical filter [-1,-2,-1,0,0,0,1,2,1]
sobel_y = [[-1, -2, -1],
           [ 0,  0,  0],
           [ 1,  2,  1]]
apply_and_save(sobel_y, 'activity2_sobel_y', normalize=False)

# Activity 3: differently sized filters
# 3a) 5x5 box blur (normalized)
box5 = np.ones((5, 5), dtype=float)
apply_and_save(box5, 'activity3_box5', normalize=True)

# 3b) 7x7 Gaussian blur (normalized)
gauss7 = gaussian_kernel(7, sigma=1.5)
apply_and_save(gauss7, 'activity3_gauss7', normalize=False)

print('\nAll activities completed. Look for the generated PNG files next to the script.')


# POOLING: MAX POOLING

# Use the current transformed image shape (height, width)
# We'll perform 2x2 max pooling to reduce each dimension by floor(2).
new_h = height // 2
new_w = width // 2
# uint8 output for visualization
newImage = np.zeros((new_h, new_w), dtype=np.uint8)

for x in range(0, new_h):
    for y in range(0, new_w):
        # map pooled coords back to original image region
        sx = x * 2
        sy = y * 2
        # take a 2x2 block (careful if image has odd size; slicing handles it)
        block = i_transformed[sx:sx+2, sy:sy+2]
        # compute max and store
        newImage[x, y] = np.max(block)

# Plot the pooled image (smaller size)
plt.figure(figsize=(5, 5))
plt.imshow(newImage, cmap='gray', vmin=0, vmax=255)
plt.title('Max-pooled image (2x2)')
plt.axis('off')
plt.show()


# Note the axes of that plot. The image is now 256x256, one-fourth of its original size, and the detected features have been enhanced despite less data now being in the image.
