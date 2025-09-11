# Basic Convolutions and Filters

This module demonstrates basic 2D convolution operations and simple pooling on a grayscale image using plain NumPy. It shows how small kernels detect edges, how normalized filters blur, and how simple max-pooling reduces spatial resolution while preserving key features.

## Overview

The `basic_convolution.py` script included in this folder is a compact, self-contained demo that:

- Loads a 2D grayscale test image (tries `skimage.data.camera()` and falls back to a synthetic gradient if unavailable).
- Performs an explicit 3x3 convolution (vertical edge detector) implemented with clear nested loops and safe dtype handling.
- Runs three small "activities" that apply common kernels (Sobel-like X and Y, box blur, Gaussian blur) and saves results as PNG files.
- Demonstrates a simple 2x2 max-pooling operation on the transformed image.

## Files

- `basic_convolution.py` — main script that performs convolutions, shows results, and saves activity images.
- `basic_convolution_activity1_sobel_x.png` — result of horizontal edge (Sobel-like X) filter.
- `basic_convolution_activity2_sobel_y.png` — result of vertical edge (Sobel-like Y) filter.
- `basic_convolution_activity3_box5.png` — 5x5 normalized box blur.
- `basic_convolution_activity3_gauss7.png` — 7x7 Gaussian blur.

> Note: The PNG files are created next to the script when you run the script; if they already exist they will be overwritten.

## Prerequisites

- Python 3.7+
- NumPy
- Matplotlib
- (optional) scikit-image for nicer sample image: `skimage` — if missing, the script falls back to a synthetic gradient image.

Install required packages with pip if needed:

```bash
pip install numpy matplotlib
# optional: pip install scikit-image
```

## How to run

Open a terminal in the `Unit3` folder and run:

```bash
python basic_convolution.py
```

What to expect when running:

- The original image will display.
- The script computes and displays a 3x3 convolution result (vertical edge detector).
- It runs three activities that apply different kernels and saves four PNG images next to the script.
- Finally, it displays a 2x2 max-pooled image derived from the transformed image.

## Code walkthrough (high level)

- Image loading: attempts to import `skimage.data.camera()`; if not found, creates a 256×256 gradient.
- Convolution: a clear, explicit nested-loop 3x3 convolution is shown first (used for demonstration).
- Reusable helpers:
  - `convolve2d(image, kernel)`: a simple padded 2D convolution returning float output.
  - `gaussian_kernel(size, sigma)`: builds a normalized Gaussian kernel.
  - `apply_and_save(kernel, name, normalize=False)`: applies a kernel, clamps results, displays and saves a PNG.
- Pooling: performs a 2×2 max-pool on the transformed image and displays it.

## Activities / Experiments

Try these experiments (the script already runs them):

1. Sobel-like horizontal filter (edge detector): `activity1_sobel_x` (saved as `basic_convolution_activity1_sobel_x.png`).
2. Sobel-like vertical filter (edge detector): `activity2_sobel_y` (saved as `basic_convolution_activity2_sobel_y.png`).
3. Blurring filters:
   - 5×5 normalized box blur (saved as `basic_convolution_activity3_box5.png`).
   - 7×7 Gaussian blur (saved as `basic_convolution_activity3_gauss7.png`).

Suggestions to explore further:

- Swap kernels or modify weights to see different edge responses.
- Increase kernel sizes (5×5, 7×7) and compare the effect on detail and smoothing.
- Replace the explicit loops with `scipy.ndimage.convolve` or OpenCV for performance.
- Try different pooling window sizes or strides.

## Expected results and notes

- Edge detectors (Sobel-like kernels) produce images emphasizing vertical or horizontal edges; such kernels usually have sum == 0.
- Normalized kernels (box, Gaussian) preserve average brightness and smooth the image.
- The script clamps float convolution outputs to [0,255] and saves uint8 PNGs for easy viewing.

If `skimage` is available you'll see the classic `camera` test image; otherwise you'll see a synthetic gradient that still clearly demonstrates filtering and pooling.

## Troubleshooting

- If the script fails to display images in your environment (headless servers), either run with a notebook that supports inline plotting or modify the script to save images only (comment out `plt.show()` calls).
- If PNG files are not created, ensure the script can write to the folder and check the printed save-paths in the script output.

## Learning outcomes

- Understand how small 2D kernels detect features like edges and how kernel normalization affects brightness.
- Learn a simple, explicit convolution implementation for education and debugging.
- See how simple pooling reduces resolution while keeping salient features.

---

For questions or suggested improvements, open an issue or edit this README.
