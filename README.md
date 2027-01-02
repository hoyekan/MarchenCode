# MarchenCode

This repo contains GPU-optimized Python (CuPy) code to compute Marchenko Green's functions and subsurface images from single-sided surface reflection data. **marchenko_gpu_optimized.ipynb** computes the **Marchenko Green's functions** and **focusing functions** from the **input reflectivity**, **direct arrival**, **focusing window** ($\Theta$), and **ground-truth Green's functions** (for comparison). **marchenko_imaging_gpu_optimized.ipynb** implements **Marchenko-based imaging** using the retrieved **upgoing Green's function** ($G^-$) and the **causal direct arrival** ($T_d$, the time reversal of the initial downgoing focusing function $f_0^+$). I embarked on this project in an effort to understand the Marchenko methods. For learners proficient in MATLAB, you can download the original version of the code in MATLAB [here](https://wiki.seg.org/wiki/Software:Marchenko_for_imaging) by [`Angus Lomas and Andrew Curtis`](https://www.geos.ed.ac.uk/~acurtis/assets/Lomas_Curtis_Geop_March_2019.pdf).

---

## Quick Start & Data Setup

1. **Download the synthetic benchmark data:** Obtain the original MATLAB package and .mat data files (ICCR_marchenko_R.mat, ICCR_marchenko_TD.mat, ICCR_marchenko_theta.mat, ICCR_marchenko_GT.mat, ICCR_marchenko_eik.mat, ICCR_marchenko_wav.mat, and ICCR_marchenko_vel.mat) from the [SEG Software Wiki](https://wiki.seg.org/wiki/Software:Marchenko_for_imaging) accompanying Lomas & Curtis (2019).
2. **Place the .mat files:**
   - **Google Colab (NVIDIA T4 or newer GPU):** Upload to /content/drive/MyDrive/Marchenko/DATA/MAT/ (the notebooks mount Google Drive automatically when running in Colab).
   - **Local GPU workstation:** Place the files in ./Marchenko/DATA/MAT/ relative to the notebook directory (no Colab dependencies required).
3. **Requirements:** Python 3.10+, cupy (e.g., pip install cupy-cuda12x), 
umpy, scipy, matplotlib, and 	qdm.
4. **Notebooks included:**
   - marchenko_gpu_optimized.ipynb — 2D Marchenko focusing-function iteration and single-focal-point Green's-function retrieval (static precomputed direct arrival + modular eikonal-based version).
   - marchenko_imaging_gpu_optimized.ipynb — Batched GPU 2D target-zone Marchenko imaging (atch_z = 32) with optional illumination normalisation.

---

## Green's Functions Estimation Using Marchenko Methods — GPU-Optimized CuPy Code

### Marchenko Method Formulas

The Marchenko method reconstructs the **Green's functions** (both upgoing and downgoing) between a subsurface virtual source (focal point $\mathbf{x}_f$) and surface receivers ($\mathbf{x}_r$) using single-sided surface reflection data and an estimate of the direct arrival.

Throughout, we use a consistent surface-first coordinate order $(\mathbf{x}_r, \mathbf{x}_f, t)$ or $(\mathbf{x}_s, \mathbf{x}_f, t)$, where $\ast$ denotes temporal convolution and $\cdot$ denotes pointwise multiplication. In the discrete implementation, the reflection response $R$ absorbs the acoustic quadrature scaling factor $(-2 \Delta t \Delta x)$.

---

### **1. Initial Focusing Functions**

#### a. Initial downgoing focusing function $f_0^+$:

$$
f_0^+(\mathbf{x}_s, \mathbf{x}_f, t) \approx T_d(\mathbf{x}_s, \mathbf{x}_f, -t)
$$

- Where:
  - $T_d(\mathbf{x}_s, \mathbf{x}_f, t)$ is the causal direct-arrival wavefield (one-way travel time) between the subsurface focal point $\mathbf{x}_f$ and surface coordinate $\mathbf{x}_s$.
  - Time reversal approximates the inverse direct transmission response $T_d^{-1}$ (exact up to transmission-loss amplitude scaling in a lossless medium).
- Implementation: Exact centered time reversal about index `mid = ts // 2` (`time_reverse_centered(direct)`, which reduces to `cp.flipud` for odd `ts` and preserves `t = 0` for even `ts`).

#### b. Initial upgoing focusing function $f_0^-$:

$$
f_0^-(\mathbf{x}_r, \mathbf{x}_f, t) = \Theta(\mathbf{x}_r, \mathbf{x}_f, t) \cdot \int_S R(\mathbf{x}_r, \mathbf{x}_s, t) \ast f_0^+(\mathbf{x}_s, \mathbf{x}_f, t) \, d\mathbf{x}_s
$$

- Where:
  - $R(\mathbf{x}_r, \mathbf{x}_s, t)$ is the surface reflection response.
  - $\Theta(\mathbf{x}_r, \mathbf{x}_f, t)$ is the symmetric focusing time window, equal to $1$ inside $|t| < t_d(\mathbf{x}_r, \mathbf{x}_f) - \epsilon$ (retaining the early/acausal focusing arrivals) and $0$ for $|t| \ge t_d(\mathbf{x}_r, \mathbf{x}_f) - \epsilon$ (removing the later Green's-function arrivals).
  - $\ast$ is temporal convolution, evaluated on the GPU via zero-padded real FFTs and batched matrix multiplication (`cp.matmul`).

---

### **2. Iterative Focusing Functions**

For $k = 1, \dots, N$ iterations:

- **Time-reversed intermediate downgoing coda** ($\tilde{m}_k^+$, stored as `mk_plus_time` in the code):

$$
\tilde{m}_k^+(\mathbf{x}_s, \mathbf{x}_f, t) = \Theta(\mathbf{x}_s, \mathbf{x}_f, t) \cdot \int_S R(\mathbf{x}_r, \mathbf{x}_s, t) \ast f_{k-1}^-(\mathbf{x}_r, \mathbf{x}_f, -t) \, d\mathbf{x}_r
$$

Reversing time (using window symmetry $\Theta(\mathbf{x}_s, \mathbf{x}_f, -t) = \Theta(\mathbf{x}_s, \mathbf{x}_f, t)$) yields the **downgoing focusing coda** $m_k^+$ (`mk_plus_coda`):

$$
m_k^+(\mathbf{x}_s, \mathbf{x}_f, t) = \tilde{m}_k^+(\mathbf{x}_s, \mathbf{x}_f, -t) = \Theta(\mathbf{x}_s, \mathbf{x}_f, t) \cdot \int_S R(\mathbf{x}_r, \mathbf{x}_s, -t) \ast f_{k-1}^-(\mathbf{x}_r, \mathbf{x}_f, t) \, d\mathbf{x}_r
$$

- **Updating the upgoing focusing function:**

$$
f_k^-(\mathbf{x}_r, \mathbf{x}_f, t) = f_0^-(\mathbf{x}_r, \mathbf{x}_f, t) + \Theta(\mathbf{x}_r, \mathbf{x}_f, t) \cdot \int_S R(\mathbf{x}_r, \mathbf{x}_s, t) \ast m_k^+(\mathbf{x}_s, \mathbf{x}_f, t) \, d\mathbf{x}_s
$$

*(Keeping $f_0^-$ outside the second application of $\Theta$ avoids repeatedly squaring a tapered window edge across iterations; for a binary mask, $\Theta^2 = \Theta$.)*

- **Total downgoing focusing function:**

$$
f_k^+(\mathbf{x}_s, \mathbf{x}_f, t) = f_0^+(\mathbf{x}_s, \mathbf{x}_f, t) + m_k^+(\mathbf{x}_s, \mathbf{x}_f, t) = f_0^+(\mathbf{x}_s, \mathbf{x}_f, t) + \tilde{m}_k^+(\mathbf{x}_s, \mathbf{x}_f, -t)
$$

---

### **3. Green's Functions**

#### a. Downgoing Green's function ($G^+$):

$$
G^+(\mathbf{x}_s, \mathbf{x}_f, t) = f_k^+(\mathbf{x}_s, \mathbf{x}_f, -t) - \int_S R(\mathbf{x}_r, \mathbf{x}_s, t) \ast f_k^-(\mathbf{x}_r, \mathbf{x}_f, -t) \, d\mathbf{x}_r
$$

#### b. Upgoing Green's function ($G^-$):

$$
G^-(\mathbf{x}_r, \mathbf{x}_f, t) = -f_k^-(\mathbf{x}_r, \mathbf{x}_f, t) + \int_S R(\mathbf{x}_r, \mathbf{x}_s, t) \ast f_k^+(\mathbf{x}_s, \mathbf{x}_f, t) \, d\mathbf{x}_s
$$

#### c. Total Green's function:

$$
G_{\text{total}}(\mathbf{x}_r, \mathbf{x}_f, t) = G^+(\mathbf{x}_r, \mathbf{x}_f, t) + G^-(\mathbf{x}_r, \mathbf{x}_f, t)
$$

*(For co-located reciprocal surface stations $\mathbf{x}_s = \mathbf{x}_r$, $G^+$ and $G^-$ share the same surface grid so $G_{\text{total}} = G^+ + G^-$, equivalently $G^- = G_{\text{total}} - G^+$.)*

---

### **4. Key Processing Steps**

1. **Spatial Tapering Window (Tukey):**
   For $N > 1$ and $0 < \alpha \le 1$ (with the limiting case $w_{\text{tukey}}(i) = 1$ for $\alpha = 0$ or $N = 1$):

$$
w_{\text{tukey}}(i) = \begin{cases}
\frac{1}{2} \left[1 + \cos\left(\pi \left(\frac{2i}{\alpha(N-1)} - 1\right)\right)\right] & 0 \leq i \leq \frac{\alpha(N-1)}{2} \\
1 & \frac{\alpha(N-1)}{2} < i < (N-1)\left(1 - \frac{\alpha}{2}\right) \\
\frac{1}{2} \left[1 + \cos\left(\pi \left(\frac{2i}{\alpha(N-1)} - \frac{2}{\alpha} + 1\right)\right)\right] & (N-1)\left(1 - \frac{\alpha}{2}\right) \leq i \leq N-1
\end{cases}
$$

- Where $\alpha$ is the taper fraction (`tp`): $\alpha = 0$ gives a rectangular window and $\alpha = 1$ gives a Hann window.

#### Comparison with Other Windows
| Window Type | Best For | Spectral Leakage |
|-------------|----------|------------------|
| Tukey       | General purpose with controllable tapering | Moderate |
| Hann        | General purpose | Good |
| Hamming     | Narrowband analysis | Fair |
| Rectangular | Transient detection | Poor |

2. **Causal Pre-Direct Arrival Mute:**
   Because $\Theta$ is symmetric in time, $1 - \Theta$ leaves negative times $t \le -(t_d - \epsilon)$ unmuted unless combined with the Heaviside step $H(t)$ ($1$ for $t \ge 0$, $0$ for $t < 0$):

$$
G_{\text{final}}(\mathbf{x}_r, \mathbf{x}_f, t) = H(t) \left(1 - \Theta(\mathbf{x}_r, \mathbf{x}_f, t)\right) G_{\text{total}}(\mathbf{x}_r, \mathbf{x}_f, t)
$$

---

### **5. Normalization (Green's-Function Visualization)**

Applied **after** the causal pre-direct arrival mute so muted pre-arrival artefacts cannot skew amplitude scaling:

$$
G_{\text{norm}}(\mathbf{x}_r, \mathbf{x}_f, t) = \frac{G_{\text{final}}(\mathbf{x}_r, \mathbf{x}_f, t)}{\max_{t,\mathbf{x}_r} \left|G_{\text{final}}(\mathbf{x}_r, \mathbf{x}_f, t)\right|}
$$

---

### **6. Reference True Green's Function (`true`)**

Computed via direct forward modeling with a causal source at the focal point $\mathbf{x}_f = (x_f, z_f)$ (for constant density $\rho$):

$$
\left( \frac{1}{c^2(x, z)} \frac{\partial^2}{\partial t^2} - \nabla^2 \right) G(x, z; x_f, z_f, t) = \delta(x - x_f)\delta(z - z_f)\delta(t), \quad G = 0 \text{ for } t < 0
$$

In variable-density acoustic media, the spatial term becomes $-\nabla \cdot (\rho^{-1} \nabla G)$ with $(\rho c^2)^{-1} \partial_t^2 G$. In practice, the stored ground truth `gt` is band-limited by convolution with the source wavelet $w(t)$.

---

### **Variable Correspondence Table**

| Math Symbol | Code Variable | Description |
|------------|---------------|-------------|
| $R$ | `sg` | Reflection response, shape `(ts, n_rec, n_src)` |
| $T_d$ | `direct` | Causal direct-arrival wavefield |
| $\Theta$ | `theta` / `filter_array` | Symmetric focusing time window |
| $f_k^+$ | `fk_plus_time` | Downgoing focusing function |
| $f_k^-$ | `fk_minus_time` | Upgoing focusing function |
| $\tilde{m}_k^+$ | `mk_plus_time` | Time-reversed intermediate downgoing coda |
| $m_k^+$ | `mk_plus_coda` | Downgoing focusing coda (`time_reverse_centered(mk_plus_time)`) |
| $G^+$ | `g_plus` | Downgoing Green's function |
| $G^-$ | `g_minus` | Upgoing Green's function |
| $w$ | `tap_vector` / `tap_gpu` | Spatial Tukey taper applied on the integration axis |
| $\alpha$ | `tp` | Taper fraction |
| $N$ | `ns` | Number of surface stations |
| $\mathbf{x}_r, \mathbf{x}_s, \mathbf{x}_f$ | — | Receiver, source, and subsurface focal point vectors |
| $S$ | — | Acquisition surface |
| $\ast$ | — | Temporal convolution operator |
| $k$ | `itr + 1` | Iteration index ($1, \dots, N$) |
| $t$ | — | Signed time |

### **Summary**

- The causal **direct arrival** $T_d$ gives $f_0^+ \approx T_d(-t)$ and defines the symmetric focusing window $\Theta$.
- Using $f_0^+$ and the **reflection response** $R$, we compute $f_0^-$.
- We iteratively update the downgoing coda $m_k^+$ and upgoing focusing function $f_k^-$ via zero-padded linear convolutions on the GPU.
- The final Green's functions $G^-$ and $G^+$ are computed from $f_k^\pm$ and $R$, and summed to form $G_{\text{total}}(\mathbf{x}_r, \mathbf{x}_f, t)$.

---

## Marchenko-Based Imaging Using Decomposed Green's Functions

### **Theoretical Expression for Marchenko Imaging**

**marchenko_imaging_gpu_optimized.ipynb** implements **Marchenko-based imaging** using the retrieved **upgoing Green's function** $G^-$ and the **causal direct arrival** $T_d$.

When a focal point $\mathbf{x}_f$ lies on a subsurface reflector, the virtual source at $\mathbf{x}_f$ reflects upward immediately at $t = 0$ and arrives at surface receiver $\mathbf{x}_r$ at the **positive** one-way travel time $t = +t_d(\mathbf{x}_r, \mathbf{x}_f)$, matching the arrival time of the causal direct wave $T_d(\mathbf{x}_r, \mathbf{x}_f, t)$.

The **Marchenko zero-lag cross-correlation imaging condition** correlates the causal direct arrival $T_d(+t)$ with the retrieved upgoing Green's function $G^-(+t)$:

$$
I_{\text{cc}}(\mathbf{x}_f) = \int_S \int_0^\infty T_d(\mathbf{x}_r, \mathbf{x}_f, t) \, G^-(\mathbf{x}_r, \mathbf{x}_f, t) \, dt \, d\mathbf{x}_r \approx \sum_{\mathbf{x}_r} \sum_{t \ge 0} T_d(\mathbf{x}_r, \mathbf{x}_f, t) \, G^-(\mathbf{x}_r, \mathbf{x}_f, t) \, \Delta t \, \Delta x_r
$$

Because $f_0^+(\mathbf{x}_r, \mathbf{x}_f, t) \approx T_d(\mathbf{x}_r, \mathbf{x}_f, -t)$ is the **time-reversed** direct arrival (supported at negative times $t = -t_d < 0$), this is equivalently the **zero-lag temporal convolution** of $f_0^+$ with $G^-$:

$$
I_{\text{cc}}(\mathbf{x}_f) = \int_S \int_{-\infty}^\infty f_0^+(\mathbf{x}_r, \mathbf{x}_f, -t) \, G^-(\mathbf{x}_r, \mathbf{x}_f, t) \, dt \, d\mathbf{x}_r = \int_S (f_0^+ \ast G^-)(\mathbf{x}_r, \mathbf{x}_f, 0) \, d\mathbf{x}_r
$$

*(A pointwise product $f_0^+(t) G^-(t) = T_d(-t) G^-(t)$ has zero overlap because $T_d(-t)$ lives at $t < 0$ while $G^-(t)$ lives at $t > 0$.)*

### **Illumination-Normalized Imaging Condition**

To compensate for depth-dependent geometrical spreading of $T_d$ without distorting relative reflector amplitudes across pixels (as per-pixel $\max |G_{\text{total}}|$ scaling would), we normalize by the direct-wave energy at each focal point:

$$
I(\mathbf{x}_f) = \frac{\sum_{\mathbf{x}_r} \sum_{t \ge 0} T_d(\mathbf{x}_r, \mathbf{x}_f, t) \, G^-(\mathbf{x}_r, \mathbf{x}_f, t)}{\sum_{\mathbf{x}_r} \sum_{t \ge 0} \left|T_d(\mathbf{x}_r, \mathbf{x}_f, t)\right|^2}
$$

### Interpretation

Unlike single-scattering migration, $G^-$ is retrieved via the coupled Marchenko equations so that overburden internal multiples are accounted for before imaging. Because only $G^-$ enters the imaging condition, the batched GPU imaging kernel bypasses computing $G^+$ and $G_{\text{total}}$ altogether.

---

##### Figure 1: Input Shot Gathers (Deterministic Surface Positions)

![](plots/01_Shot_Gathers.png)

##### Figure 2: Focusing Functions (Initial and After 5 Iterations)

![](plots/02_Focusing_Functions.png)

##### Figure 3: Estimated Green's Functions vs. Ground Truth

![](plots/03_Greens_Functions.png)

##### Figure 4: Modular Eikonal-Driven Green's Function Retrieval ( = 1000\text{ m},\ z = 800\text{ m}$)

![](plots/marchenko.png)

##### Figure 5: Velocity Model with Targeted Imaging Area

![](plots/01_Velocity_Model_Area.png)

##### Figure 6: Batched 2D Marchenko Image (Full Model Extent and Zoomed Target Zone)

![](plots/02_Marchenko_Image_Full.png)

![](plots/03_Marchenko_Image_Zoomed.png)

---

### Key References

1. **Lomas, Angus**, and **Andrew Curtis**. "An introduction to Marchenko methods for imaging." *Geophysics* 84, no. 2 (2019): F35–F45. Download the paper [here](https://pubs.geoscienceworld.org/seg/geophysics/article/84/2/F35/569232/An-introduction-to-Marchenko-methods-for-imagingAn), and the original MATLAB code [here](https://wiki.seg.org/wiki/Software:Marchenko_for_imaging).
