# Network and training settings

Every value below is read from the code that produced the paper's results (`aq/model.py`, `aq/train.py`,
`aq/data.py`, `aq/adapt.py`). The code is the reference if this page and the code ever differ.

## Network (`aq/model.py`)

| Part | Layers |
|---|---|
| Image branch | timm `efficientformerv2_s0`, ImageNet-1k weights, pooled features (other backbones: `efficientformerv2_s2`, `resnet50`, `mobilenetv2_100`, `iformer_m.in1k`) |
| Weather branch (3 inputs) | Linear 3→128, BatchNorm, ReLU, Dropout 0.3; Linear 128→256, BatchNorm, ReLU, Dropout 0.5 |
| DCT branch (optional, 1,024 inputs) | Linear 1024→256, BatchNorm, ReLU, Dropout 0.5 |
| Gate | Linear D→512, ReLU, Linear 512→1, Sigmoid (D = width of the concatenated branch outputs) |
| Regression head (input g·z) | Linear D→512, BatchNorm, ReLU, Dropout 0.5; Linear 512→256, BatchNorm, ReLU, Dropout 0.5; Linear 256→1 |
| Classification head (input z) | as the regression head, last layer 256→number of classes |

The gate and both heads run in float32 even under mixed precision.

## Inputs (`aq/data.py`, `aq/cache.py`)

- Training images: 256×256 cache, random resized crop to 224×224 (scale 0.8–1.0 of the area, aspect ratio 3/4–4/3),
  random horizontal flip.
- Evaluation images: the full frame resized to 224×224 (a 2025–26 frame is first cropped to its crop box in the
  manifest, which removes the text overlay and keeps the 2024 aspect ratio).
- Both: ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225).
- Weather: relative humidity, temperature and wind speed, standardised with the mean and standard deviation of the
  run's training rows (stored in the run's `config.json` and in the exported model's sidecar file).
- DCT features: greyscale frame resized to 224×224, OpenCV orthonormal 2-D DCT-II, top-left 32×32 coefficients.

## Training (`aq/train.py`)

| Setting | Value |
|---|---|
| Loss | 0.6 × Huber (δ = 1) on the regression output + 0.4 × focal loss (γ = 2) on the class output, on unscaled targets |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Learning-rate schedule | ReduceLROnPlateau on validation RMSE: factor 0.5, patience 5 epochs, minimum 1e-6 |
| Batch | 16 (last incomplete batch dropped) |
| Gradient clipping | global norm 1.0 |
| Epochs | at most 50; early stopping after 15 epochs without a lower validation RMSE |
| Precision | bfloat16 mixed precision for training; the kept epoch (lowest validation RMSE) is scored in float32 with TF32 off |
| Seed | 42 |
| Imbalance variants (PM2.5) | class-weighted cross-entropy, oversampling and undersampling, inversely proportional to class size |

## Training-size controls (`aq/splits.py`)

Same network, recipe and early stopping as training; only the training rows differ. Validation and test rows are those of the reference split.

| Control | Training rows |
|---|---|
| Site-specific training (`transferseen`) | each transfer fold's pool plus the test station's own frames of the other half-year (not the validation month, no month-edge or validation-buffer day), drawn at random to that fold's transfer training size (seed 20261219) |
| Subsampled month CV, frames (`month6sub`) | each month-CV fold's training frames drawn at random to 5,884, the median transfer training size (seed 20261218) |
| Subsampled month CV, days (`month6day`) | each month-CV fold's training station-days drawn at random as whole days until 5,884 frames, the last day cut to the exact count (seed 20261220); 553 to 559 station-days, as transfer's 535 to 567 |

## Adaptation (`aq/adapt.py`)

| Setting | Value |
|---|---|
| Start | the transfer run's kept network |
| Data | k consecutive available days (k = 1, 3, 7, 14, 28; nested) of the test station's frames that site-specific training may use, from one random start per fold (seed 20261219) |
| Optimiser | AdamW, learning rate 1e-5, weight decay 1e-4, all layers trained |
| Batch | 16 (last smaller batch kept) |
| Epochs | 20, the last one is used (no labelled frame of the station is left for model selection) |
| Batch normalisation | statistics frozen (evaluation mode) |
| Weather | standardised with the transfer network's own training statistics |
| Loss, augmentation, precision, clipping | as in training |
