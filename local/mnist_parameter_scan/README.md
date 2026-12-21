# How do eight image transformations affect posterior variance on MNIST?

**Stronger Gaussian blur increased the mean log posterior variance in all 10 latent dimensions. Dimming the strokes also increased it, while brightening them decreased it.**

We used the authors' frozen Burgess VAE ($d_z=10$, $\beta=0.1$) to encode each of the 10,000 MNIST test images before and after each transformation. The findings below apply to this checkpoint.

## 1. What changes in the input images?

![Eight transformations of the same handwritten 7, with the original outlined in blue](latent_dim_10/figures/examples_full.png)

Each row varies one parameter. The blue outline marks the original image. Gaussian blur and noise start at zero. In the other six rows, the original sits in the center, with negative changes to the left and positive changes to the right. All images use the same grayscale range.

Compare the first and third rows. Blur spreads brightness from stroke edges to neighboring pixels, while the ink intensity adjustment scales pixel values directly.

## 2. Full scans in the original parameter units

![Changes in mean log posterior variance for each latent dimension across all eight scans](latent_dim_10/figures/full_scan_preview.png)

Each thin colored line represents one of the 10 active latent dimensions. The black line averages their responses. The vertical axis shows the change in mean log posterior variance for dimension $j$ under transformation $T$. Positive values indicate a broader posterior on average. Axis ranges vary across panels.

$$
\Delta\langle\ell_j\rangle =
\left\langle\ln\sigma_j^2(T(x))-\ln\sigma_j^2(x)\right\rangle_x .
$$

**Gaussian blur (a)** suppresses fine detail while preserving the sum of pixel intensities in each image. All 10 dimensions responded positively at every nonzero blur level. At a blur standard deviation of 1 pixel, the mean response was +0.619. The geometric mean of the posterior variances therefore rose to $e^{0.619}\approx1.86$ times its original value. This is consistent with the model allowing a broader posterior when less detail remains, although the scan alone cannot establish the mechanism.

**Ink intensity (c)** multiplies pixel values by a factor and clips the result to $[0,1]$. A factor of 0.8 gave a mean response of +0.297, while a factor of 1.2 gave −0.131. The responses differ in magnitude. When the strokes brighten, pixels already close to white can saturate, so equal percentage adjustments in opposite directions can produce unequal pixel changes.

> **Researcher's comment (hypothesis)** Gaussian blur increases posterior variance, while stronger strokes decrease it. One possible explanation for the decrease is that when the strokes become more pronounced, the distribution of samples similar to the given image becomes narrower.

## 3. Comparing transformations at matched pixel RMS

![Per-dimension responses at matched pixel RMS and fitted slopes for positive and negative parameter changes](latent_dim_10/figures/fig5_matched.png)

The left panels use the root mean square (RMS) of pixel differences between transformed and original images. We matched four RMS levels across the full test set (0.010, 0.015, 0.020, and 0.025). The top row shows parameter increases and the bottom row shows decreases. Both horizontal axes measure nonnegative perturbation magnitude. In the right panels, each dot shows the mean fitted slope across dimensions, and each horizontal bar spans one standard deviation on either side of the mean.

At an RMS of approximately 0.025, the mean response was **+0.190** for Gaussian blur, **+0.125** for dimmer strokes, and **−0.093** for brighter strokes. The two intensity adjustments still produced opposite responses at matched RMS. Both blur and dimming broadened the posterior, yet blur preserved total pixel intensity. Total intensity alone therefore cannot explain both responses.

## Reproduce the experiment

Download the [MNIST test images](https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz) and the authors' [10-dimensional checkpoint for β = 0.1](https://huggingface.co/Shayla216/jet-vae-models/resolve/main/nonjet/mnist/z10_beta0.1/model.pt). Keep the images compressed. From this directory, run the following commands with Python 3.12 and the paths to those two files.

```sh
python -m pip install torch==2.10.0 numpy==1.26.0 scipy==1.13.1 Pillow==10.4.0 pandas==2.2.2 matplotlib==3.10.7
python scripts/scan.py --images /path/to/t10k-images-idx3-ubyte.gz --checkpoint /path/to/model.pt
```

The [scan](scripts/scan.py) checks both SHA-256 digests, resizes images to 32 × 32 with bilinear interpolation and runs inference on CPU. Each transformation starts from the original image. Noise levels share a fixed noise draw (seed 1234). Stroke width blends the input with a 3 × 3 grayscale erosion or dilation. Geometric transforms use bilinear interpolation and zero padding, which can affect the response to subpixel shifts.

The [plotting code](scripts/plot.py) runs automatically. It fits a line with a free intercept to the four nonzero RMS points per direction and latent dimension. The run writes the figures to `latent_dim_10/figures/` and the tables `summary.csv`, `coordinates.csv` and `slopes.csv` to `latent_dim_10/results/`.
