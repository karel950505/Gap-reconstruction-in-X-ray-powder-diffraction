# Gap Filling Library (`gap`)
**Comprehensive Documentation and Example Guide**

## 1. Overview
The `gap` library is a robust Python package designed for signal processing, background estimation, and missing data imputation. Originally developed for physical sciences (like X-ray diffraction patterns where gaps may exist due to detector gaps) and biomedical signals (like ECG), it combines time-domain modeling with frequency-domain filtering to reconstruct missing portions of 1D signals seamlessly.

It primarily uses a hybrid approach:
1. **Autoregressive (AR) Modeling:** Provides a solid initial guess for the gap region.
2. **Papoulis-Gerchberg (PG) Algorithm:** An iterative technique using the Discrete Cosine Transform (DCT) to enforce bandwidth constraints and refine the signal.
3. **Whittaker-Eilers Smoothing:** Ensures smooth transitions and reduces noise.
4. **Bruckner Background Estimation:** Isolates the signal baseline.

---

## 2. Algorithmic Foundations

### Autoregressive (AR) Reconstruction
When data is missing in the middle of a signal, simple interpolation often fails to capture the oscillatory nature of the signal. The library uses an Autoregressive model (`statsmodels.tsa.ar_model.AutoReg`) to predict the gap values.
- **Forward & Backward Prediction:** It trains one AR model on the data preceding the gap to predict forward, and another AR model on the data succeeding the gap to predict backward.
- **Cross-Fading:** The two predictions are blended inside the gap using a non-linear cross-fading weight function (`cross_fading(n, length)`) to avoid abrupt discontinuities at the gap boundaries.

### Papoulis-Gerchberg (PG) Algorithm
The PG algorithm is a powerful iterative method for band-limited signal extrapolation. 
- **Iteration Step:** 
  1. Transform the signal into the frequency domain using the Orthogonal Discrete Cosine Transform (DCT).
  2. Apply a low-pass filter by zeroing out frequencies above a specific `cutoff frequency`.
  3. Apply an Inverse DCT to bring the signal back to the real domain.
  4. Restore the *known* original data points outside the gap (and optionally clip to a background threshold).
- **Optimization:** The library optimizes this process by using O(N log N) `scipy.fftpack` operations instead of explicit dense matrices.

### Whittaker-Eilers Smoothing
To handle noise, the Whittaker-Eilers filter minimizes a penalized least-squares objective function:
$$ S = \sum (y_i - z_i)^2 + \lambda \sum (\Delta^2 z_i)^2 $$
Where $\lambda$ controls the smoothness. The library solves this using highly efficient Sparse Matrix linear algebra (`scipy.sparse.linalg.spsolve`), dropping computational complexity from $O(N^3)$ to $O(N)$.

### Cross-Validation Error (CVE)
Finding the optimal `cutoff frequency` for the PG algorithm is tricky. The library dynamically evaluates frequencies using a validation approach (`metrics.py`). It randomly masks a portion of the *known* data, runs the PG reconstruction, and compares the reconstructed known points against the ground truth. The frequency that yields the lowest error (CVE) is chosen.

---

## 3. Module Reference

### `gap.reconstruction`
*   `ar_reconstruction(data, mask, lags=30)`: Identifies contiguous gaps in `mask` and patches them using forward and backward AR predictions.
*   `papoulis_gerchberg_step(...)`: Performs a single iteration of the PG algorithm in O(N log N) time.
*   `papoulis_gerchberg_dstm(datao, mask, cutf, error, steps, type='hard', back=None)`: The main PG loop. Exits when the Mean Squared Error (MSE) between iterations drops below `error` or when `steps` are exhausted.

### `gap.smoothing`
*   `whittaker_eilers_filter(data, lambda_, compute_error=False)`: Smooths data. Set `lambda_` higher for smoother curves. 
*   `cross_fading(n, length)`: Computes the polynomial fade weight used to merge AR predictions.

### `gap.background` & `gap.threshold`
*   `bruckner_background(data, window, times, bruckner_thresh=False)`: Computes a baseline envelope by alternating moving average convolutions and minimum value extractions.
*   `bthres(data)`: Clips large peaks to $3 \cdot \text{mean} - 2 \cdot \text{min}$ to prevent large peaks from pulling the background upward.

### `gap.metrics`
*   `calculate_cve(...)`: Evaluates multiple cutoff frequencies, applies random sampling masks, calculates validation MSE, and returns the best cutoff frequency and the corresponding reconstructed signal.

---

## 4. Understanding the Example Notebook (`gap.ipynb`)

The provided Jupyter Notebook walks through an end-to-end missing data imputation pipeline on physical data (`zno_ellipsoid.inte`).

### Step 1: Loading & Downsampling
```python
file = 'zno_ellipsoid.inte'
data = np.loadtxt(file)
decimation = 5.0
data_decimated = data[::int(decimation)]
```
The data is loaded and decimated (downsampled by 5) to speed up iterations for exploratory analysis.

### Step 2: Setting up the Gap & Initial Guesses
```python
mask = gap_mask(gap_start=4.0, gap_end=4.5, data=data_decimated)
data_reconstructed = ar_reconstruction(data_decimated, mask, lags=30)
background_signal = bruckner_background(data_decimated, window_size=80, times=150)
```
A mask array is generated where the defined gap (4.0 to 4.5 2Theta/time) equals 0, and known data equals 1. The AR model provides a smooth base-layer bridge over the gap. The background is extracted using the Bruckner technique.

### Step 3: Spectral Exploration Loop
The notebook defines a range of possible cutoff frequencies `freq_values`. It iterates through each frequency:
1. Runs `papoulis_gerchberg_dstm` using the AR reconstruction as the starting point.
2. Smooths the result with `whittaker_eilers_filter`.
3. Computes 4 metrics for the given cutoff frequency:
   - **MSE (Mean Squared Error)**: Deviation between smoothed prediction and original known points.
   - **Overall Error**: Absolute total difference for known points.
   - **Frequency Sparsity**: The index capturing 99.9% of the spectral power.
   - **CVE**: Computed separately via random sampling of known valid points.

### Step 4: Analysis & Interactivity
The script then plots all four metric curves to visualize where the error minimums lie. It ranks the Top 10 cutoff frequencies for each metric in tabular format.
Finally, an interactive widget (`ipywidgets.interact`) is instantiated. It allows the user to explore the reconstructed signals side-by-side using the best cutoff frequencies found by their preferred metric (e.g., viewing the top 5 reconstructions optimized for CVE).

---

## 5. Use Cases

1. **X-Ray Diffraction (XRD) & Crystallography:**
   Detectors often have physical gaps between sensor modules, leaving blank bands in the $2\Theta$ spectrum. The `gap` library can reconstruct the missing Bragg peaks by looking at the frequency components of the visible peaks.
2. **ECG / Biomedical Signals:**
   Sensor disconnections or interference spikes in electrocardiograms can be scrubbed and replaced using `gap_mask`, while the AR+PG algorithm accurately hallucinates the missing periodic QRS complexes.
3. **Astronomy & Spectroscopy:**
   Filling in missing spectral lines blocked by atmospheric absorption or instrument limitations.

## 6. Getting Started
1. Import the library: `from gap import *`
2. Define a boolean mask for your data (0 for gap, 1 for valid).
3. Use `ar_reconstruction` to initialize.
4. Pass the initialized data to `calculate_cve` to automatically find the best cutoff frequency and optimal reconstruction!