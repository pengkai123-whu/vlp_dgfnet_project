# VLP-DGFNet

Reference implementation of the two-stage visible-light positioning pipeline described in the ESWA manuscript. The ranging network predicts eight anchor distances and their observation-dependent uncertainties from dual-channel CWT features. A dynamic graph positioning model then uses anchor coordinates, predicted distances, and uncertainties to estimate the receiver's horizontal coordinates.

## Project files

- `config.json`: data paths, trajectory splits, anchor coordinates, and model/training settings.
- `preprocess.py`: constructs dual-channel CWT features from the stored CEEMDAN components and aligns position labels.
- `run.py`: trains the ranging and positioning models, selects checkpoints using validation trajectories, and evaluates the test trajectories.
- `vlp_dgfnet/data.py`: loads processed trajectory files and checks their tensor shapes.
- `vlp_dgfnet/models.py`: ranging and dynamic graph positioning network definitions.

## Data placement

Place the research data in the following layout relative to this project directory. The default paths in `config.json` and `preprocess.py` use this layout; command-line path options can point to another location.

```text
visible_light/
├── data/                                  # Place the data files here
│   ├── raw/
│   │   ├── train_data/                    # Place TrainData1.pth ... TrainData9.pth here
│   │   └── data_with_position/
│   │       └── Traindata/                 # Place Traindata1.txt ... Traindata9.txt here
│   └── processed/
│       └── cwt_data_dual_with_pos/        # Place processed TrainData1.pth ... TrainData9.pth here
└── vlp_dgfnet_project/                    # This project
```

Raw `TrainData{i}.pth` files must contain `signals` with shape `[N, 5, 1000]` and `d_true` with shape `[N, 8]`. The five stored CEEMDAN components are used to reconstruct the waveform and form the IMF1-removed branch. The matching text file must have one row per observation; columns 1033 and 1034 (one-based indexing) provide horizontal receiver coordinates in meters. Alternatively, a raw `.pth` file may include `positions` with shape `[N, 2]`, in which case `preprocess.py` reads positions directly from that tensor.

Processed files consumed by `run.py` must contain:

| Key | Shape | Meaning |
| --- | --- | --- |
| `cwt_images` | `[N, 2, 64, 1000]` | Log-magnitude CWT maps for the raw and IMF1-removed waveform streams |
| `labels` | `[N, 8]` | Anchor-to-receiver distances in meters |
| `positions` | `[N, 2]` | Horizontal receiver coordinates in meters |

Keep LED ordering consistent across `d_true`/`labels` and `led_coords_m` in `config.json`.

## Environment

The manuscript reports PyTorch 2.9 with CUDA 12.9 on an NVIDIA RTX 5060 workstation. CPU execution is also supported. Install the listed dependencies with:

```powershell
python -m pip install -r requirements.txt
```

For a CUDA-enabled PyTorch build, use the installation command for your system from [pytorch.org](https://pytorch.org/get-started/locally/).

## Preprocessing

The preprocessing script starts from the five stored CEEMDAN components; it does not perform waveform acquisition or CEEMDAN decomposition. It sums all five components for the raw stream, removes component 1 for the complementary stream, applies the Complex Morlet CWT (`cmor1.5-2.0`) with 64 scales, and computes `log(1 + |CWT|)`. The sampling interval is taken from `sampling_hz` in `config.json` (0.5 ms at 2 kHz).

From the project directory, preprocess a trajectory with:

```powershell
python preprocess.py --trajectory 1
```

Repeat for each trajectory required by the configured split. By default, generated files are written to `outputs/preprocessed/`. To train from those files, set `data_dir` in `config.json` to `outputs/preprocessed` (paths are resolved relative to `config.json`). You can override the input and output paths directly:

```powershell
python preprocess.py --trajectory 1 `
  --input-dir ..\data\raw\train_data `
  --position-dir ..\data\raw\data_with_position\Traindata `
  --output-dir outputs\preprocessed
```

Existing output files are not overwritten unless `--overwrite` is supplied.

## Training and evaluation

Choose the trajectory IDs for training, validation, and testing in `config.json` using `train_trajectories`, `val_trajectories`, and `test_trajectories`. The lists must be nonempty, use positive integer IDs, and be pairwise disjoint. The packaged configuration uses trajectories 1–7 for training, trajectory 8 for validation, and trajectory 9 for testing, matching the split used for the manuscript's reported results. Changing the split defines a different experiment and will not reproduce those reported metrics.

Run both training stages and test evaluation with:

```powershell
python run.py --device auto --output outputs/full
```

`auto` selects CUDA when available and otherwise uses the CPU. With the manuscript configuration, the ranging network trains for 300 epochs: 50 MSE warm-up epochs followed by heteroscedastic Gaussian NLL, using AdamW (learning rate `1e-3`, weight decay `1e-4`, batch size 16). The best post-warm-up checkpoint is selected by validation ranging MAE. The positioning network trains for 150 epochs using Adam (learning rate `2e-3`, batch size 16), ReduceLROnPlateau scheduling, and gradient-norm clipping. Its checkpoint is selected by validation mean position error. Top-K anchor selection uses `K=5`.

During training, the ranging network applies feature-domain Gaussian perturbations and amplitude scaling. They are disabled automatically during validation and inference. Distances and coordinates inside the models are in meters; error metrics in `metrics.json` are reported in centimeters.

The output directory contains `ranging_best.pt`, `graph_best.pt`, and `metrics.json`. The metrics file records the device, trajectory split, sample counts, test errors, parameter counts, and run configuration.

## Scope of reported runtime

The Jetson Nano B01 latency reported in the manuscript was measured on that embedded host. `run.py` is the training/evaluation entry point and does not generate the manuscript's Table 18 device profile. Reproducing that profile requires timing the full preprocessing and inference chain on the same Jetson Nano setup. Runtime and numerical results can vary with hardware, software versions, and device-specific operations.
