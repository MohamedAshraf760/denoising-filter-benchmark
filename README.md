# Denoising & Edge-Preserving Filter Benchmark

Self-contained OpenCV & NumPy benchmark that synthesizes a deterministic `512×384` geometric test target (smooth color gradient, slanted polygon, diagonal stripes, concentric circles, solid swatches, checkerboard, and crisp text) with zero external datasets required. Corrupts it with additive Gaussian noise (`σ = 22`) and impulse salt-and-pepper noise (`6%`), then benchmarks five OpenCV filters head-to-head on PSNR, luminance SSIM (Wang et al., 2004 — `11×11` Gaussian window, `σ = 1.5`, `C1 = (0.01·255)²`, `C2 = (0.03·255)²`), Sobel gradient correlation, and runtime, outputting a 3×4 diagnostic panel with OpenCV-rendered bar charts. Built for CSE381 at MSA University.

![3x4 denoising benchmark panel comparing Box, Gaussian, Median, Bilateral, and NLM filters on Gaussian and salt-and-pepper noise](demo.jpg)

## Results (`512×384` Synthetic Target, `seed = 42`)

### Gaussian Noise (`σ = 22`)

| Filter | Parameters | PSNR (dB) | Δ vs. Noisy | SSIM |
| :--- | :--- | :---: | :---: | :---: |
| Noisy | `σ = 22` | `21.7` | — | — |
| Box | `5×5` | `17.9` | `-3.8` | `0.75` |
| Gaussian | `5×5` | `20.3` | `-1.4` | `0.82` |
| Median | `5×5` | `23.2` | `+1.5` | `0.88` |
| **Bilateral** | `d=9, σColor=75, σSpace=75` | **`32.4`** | **`+10.7`** | **`0.94`** |
| NLM | `h=10, hColor=10, template=7, search=21` | `26.2` | `+4.5` | `0.89` |

### Salt & Pepper Noise (`6%`)

| Filter | Parameters | PSNR (dB) | Δ vs. Noisy | SSIM |
| :--- | :--- | :---: | :---: | :---: |
| Noisy | `6%` (`3%` salt / `3%` pepper) | `16.9` | — | — |
| Box | `5×5` | `17.6` | `+0.7` | `[paste from Colab]` |
| Gaussian | `5×5` | `19.6` | `+2.7` | `0.68` |
| **Median** | `5×5` | **`23.2`** | **`+6.3`** | **`0.95`** |
| Bilateral | `d=9, σColor=75, σSpace=75` | `17.2` | `+0.3` | `[paste from Colab]` |
| NLM | `h=10, hColor=10, template=7, search=21` | `17.6` | `+0.7` | `[paste from Colab]` |

*(Run the CLI locally or paste the Colab stdout table here if you also want `GradCorr` and `Time(ms)` columns filled in.)*

## How to run
```bash
git clone [https://github.com/MohamedAshraf760/denoising-filter-benchmark.git](https://github.com/MohamedAshraf760/denoising-filter-benchmark.git)
cd denoising-filter-benchmark
pip install -r requirements.txt
python denoising_benchmark.py
```
To benchmark your own photo instead of the synthetic target:
```bash
python denoising_benchmark.py --image path/to/image.jpg --gauss-sigma 22 --sp-amount 0.06
```
Output written to `outputs/denoise_panel.jpg`.

## What I learned
No single denoiser wins across both noise models: on `σ = 22` Gaussian noise, Bilateral filtering (`32.4 dB`, `SSIM 0.94`) outperformed Non-Local Means (`26.2 dB`, `SSIM 0.89`) by `+6.2 dB` because its dual spatial/color weighting smoothed flat gradients and swatches while leaving sharp high-contrast edges intact. Meanwhile, naive linear `Box` (`17.9 dB`) and `Gaussian` (`20.3 dB`) blurs scored *worse* than the noisy input (`21.7 dB`) because blurring the stripes, checkerboard, and crisp text generated large edge MSE penalties. On `6%` salt-and-pepper noise, Bilateral collapsed (`17.2 dB`) because extreme `0`/`255` impulse pixels exceed `σColor = 75` and get treated as edges to protect, whereas `Median (5×5)` (`23.2 dB`, `SSIM 0.95`) removed the impulses cleanly while slightly rounding fine text and sharp corners.

## References
* Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, *"Image Quality Assessment: From Error Visibility to Structural Similarity,"* *IEEE Transactions on Image Processing*, vol. 13, no. 4, pp. 600–612, April 2004.

## Built with
Python · OpenCV · NumPy

## License
MIT
