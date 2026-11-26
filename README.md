# MTJ motion encoder — benchmark data, pre-computed features and code

Resources for

> **A robust and efficient vehicle velocity estimation pipeline based on short-term memory with object simplification**

The pipeline replaces the brightness-constancy assumption of optical flow with a short-term
memory realised in a magnetic tunnel junction (MTJ). Joule heating from the previous frame
shifts the switching probability of the device, so motion is read out from inter-frame thermal
history rather than from pixel-intensity gradients. A YOLO detector supplies solid axis-aligned
crops and a lightweight convolutional regressor outputs radial and tangential velocity.

---

## What is hosted where

| | Contents | Purpose |
|---|---|---|
| **Zenodo** | Raw frame pairs, ground-truth labels, sensor-noise variants, Moving-MNIST task suite | A **benchmark**: test your own motion encoder on the same inputs |
| **This repository** | Pre-computed MTJ feature maps, the regression network, ground-truth labels, sample frames | Reproduce every number in the paper |

The MTJ thermal model that converts frame pairs into feature maps is **not distributed** —
the calibrated heating and cooling coefficients are held by the authors and are available
from the corresponding author upon reasonable request. The **output** of that model is
released here in full, so all downstream results are reproducible without it.

---

## 1. Benchmark data (Zenodo)

| File | Size | Contents |
|---|---|---|
| `blender14k-ID data.zip` | 486 MB | 14,000 frame pairs (28,000 JPG, 960 × 540) + `labels/labels.csv` |
| `gaussian_noise_l1.zip` | 1.5 GB | additive Gaussian noise, σ = 0.04 |
| `gaussian_noise_l2.zip` | 2.1 GB | additive Gaussian noise, σ = 0.08 |
| `gaussian_noise_l3.zip` | 2.4 GB | additive Gaussian noise, σ = 0.12 |
| `impulse.zip` | 2.1 GB | salt-and-pepper impulse noise |
| `shot.zip` | 1.4 GB | Poisson shot noise |
| `speckle.zip` | 1.7 GB | multiplicative speckle noise |
| `moving_mnist.zip` | 31 MB | 15 Moving-MNIST-style tasks (92,000 PNG, 28 × 28) |

Each noise condition is a separate archive, so a single perturbation can be
downloaded and evaluated on its own.

Zenodo record: **https://doi.org/10.5281/zenodo.24548592** · checksums in `data/_SHA256.txt`

### 1.1 Blender14k

```
mtj-ID data/
  images/   {image_index}_1.jpg    first frame
            {image_index}_2.jpg    second frame
  labels/   labels.csv
```

`labels.csv` — one row per pair:

| Column | Unit | Meaning |
|---|---|---|
| `image_index` | — | image id, 0 … 13,999 |
| `v_r` | m s⁻¹ | radial velocity (positive = receding) |
| `v_t` | m s⁻¹ | tangential velocity |
| `cam_focal` | mm | focal length |
| `cam_rot_x/y/z` | rad | camera rotation |
| `cam_loc_x/y/z` | scene units | camera position |
| `lighting_strength` | — | light intensity of the render |
| `cam_dist` | m | camera-to-vehicle distance |

The noise archives contain **no label file** — their folders reuse the same
`image_index` values, so use `data/labels_blender14k.csv`.

Each archive holds **5,600 JPG = 2,800 pairs × 2 frames**, named
`{image_index}_1.jpg` / `{image_index}_2.jpg`, laid out as

```
gaussian_noise_l1.zip  ->  gaussian_noise_l1/{image_index}_1.jpg, _2.jpg, ...
gaussian_noise_l2.zip  ->  gaussian_noise_l2/...
gaussian_noise_l3.zip  ->  gaussian_noise_l3/...
impulse.zip            ->  impulse/...
shot.zip               ->  shot/...
speckle.zip            ->  speckle/...
```

The three Gaussian levels correspond to σ = 0.04, 0.08, 0.12. All archives are
independent of one another and cover the same 2,800 validation pairs.

### 1.2 Moving-MNIST tasks

```
velocity_rect/
  images/  rect_0000_0.png   first frame
           rect_0000_1.png   second frame
  labels/  labels.csv
```

| Task | Pairs | Label file |
|---|---|---|
| `mnist` | 4,000 | `prefix, direction` — direction ∈ {0, 1, 2, 3} |
| `velocity_rect`, `velocity_circle`, `velocity_ellipse`, `velocity_diamond` | 3,000 each | `prefix, dx` — dx ∈ {±1, …, ±5} |
| `velocity_stripe`, `..._stripe2` … `..._stripe5` | 3,000 each | `prefix, dx` |
| `velocity_stripe_h1` … `velocity_stripe_h5` | 3,000 each | `prefix, dx` |

All images 28 × 28, 8-bit grayscale.

### 1.3 Train / validation split

Every result uses the split below (`seed = 42`, 20 % validation). The 2,800 validation
indices are exactly the pairs contained in `blender14k_robustness.zip`.

```python
import pandas as pd, numpy as np

df  = pd.read_csv("data/labels_blender14k.csv").sort_values("image_index").reset_index(drop=True)
rng = np.random.RandomState(42)
idx = rng.permutation(len(df))
val_size = int(len(df) * 0.2)              # 2800
val_idx, train_idx = idx[:val_size], idx[val_size:]
```

---

## 2. Pre-computed MTJ features (this repository)

```
features/mtj_features_blender14k.npz      15.5 MB
```

| Array | Shape | dtype | Meaning |
|---|---|---|---|
| `features` | (14000, 128, 128) | float32 | MTJ probability map, one per frame pair |
| `image_index` | (14000,) | int32 | maps row *k* to `image_index` of the Blender14k labels |

Each map is the fraction of 64 Monte-Carlo cycles in which a site spikes under the
thermally heated state but not under the initial state — i.e. the short-term-memory motion
feature. About 94 % of the entries are zero; values lie in [0, 0.72].

```python
import numpy as np

d    = np.load("features/mtj_features_blender14k.npz")
feat = d["features"]                    # (14000, 128, 128)
idx  = d["image_index"]                 # (14000,)
mtj  = feat[idx == 0][0]                # probability map of pair 0
```

---

## 3. Code

```
models/
  HybridSpeedRegressor_m.py    Hybrid-m network
data/
  labels_blender14k.csv        ground-truth labels
features/
  mtj_features_blender14k.npz  pre-computed MTJ feature maps
samples/
  id/                          10 frame pairs from Blender14k
  robustness/                  5 Gaussian-noise frames
```

### 3.1 Build the four-channel input and run the network

```python
import numpy as np, torch
from models.HybridSpeedRegressor_m import HybridSpeedRegressor

mtj  = feat[None]                                               # from the archive above
gx   = np.gradient(feat, axis=1)[None]                          # horizontal gradient
gy   = np.gradient(feat, axis=0)[None]                          # vertical gradient
dist = np.full_like(mtj, (cam_dist - dist_mean) / dist_std)     # normalised camera distance

x = torch.from_numpy(np.concatenate([mtj, gx, gy, dist], axis=0)).float()[None]

model  = HybridSpeedRegressor(in_channels=4)
v, mag = model(x)                                               # v = (v_r, v_t), mag = |v|
```

Channel order is **`[MTJ, ∂x, ∂y, dist]`**. Dropping the fourth channel gives the
three-channel variant used for the depth ablation and the real-video demonstration.

| Hyper-parameter | Value |
|---|---|
| Channel widths | 32 → 56 → 88 → 128 → 192 |
| Blocks per stage | 1 / 2 / 3 / 1 |
| Fusion dimension | 80 per stage (320) + 3 physical statistics = 323 |
| Heads | velocity (2 outputs) + auxiliary magnitude (1 output) |
| Parameters | ≈ 500 K |

### 3.2 Notes

The Moving-MNIST task images and their labels are distributed on Zenodo; the generators that
produced them are not part of this repository.

---

## 4. Citation

```bibtex
@article{Tang2026mtj,
  title  = {A robust and efficient vehicle velocity estimation pipeline based on
            short-term memory with object simplification},
  author = {Tang, Jiuxuan and Liu, Jingli and Yang, Kezhou},
  year   = {2026}
}
```

## 5. Licence

- Code — MIT (`LICENSE`)
- Data and features — CC BY-SA 4.0 (`LICENSE-data`)

