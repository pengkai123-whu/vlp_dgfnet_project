# VLP-DGFNet

Reference implementation of the two-stage visible-light positioning pipeline. The ranging network predicts eight anchor distances and their observation-dependent uncertainties from a dual-channel CWT representation. A dynamic graph positioning model then uses the anchor coordinates, distances, and uncertainties to estimate the receiver's horizontal coordinates.

## What is included

- `preprocess.py`: builds the raw and IMF1-removed CWT channels from the stored CEEMDAN components and aligns the position labels.
- `run.py`: trains the ranging model and the positioning model in sequence, selects checkpoints using the validation trajectories, and evaluates the held-out test trajectory.
- `vlp_dgfnet/data.py`: loads precomputed feature files without mixing samples across trajectory files.
- `vlp_dgfnet/models.py`: ranging network and dynamic graph positioning network.
- `config.json`: paper-aligned data splits, anchor locations, signal settings, and training hyperparameters.

## Environment

The manuscript reports training with PyTorch 2.9 and CUDA 12.9 on an NVIDIA RTX 5060 workstation. The listed dependencies also support CPU execution. Install them with:

```powershell
python -m pip install -r requirements.txt
```

For a CUDA-enabled PyTorch installation, follow the installation command for the CUDA version supported by your system at [pytorch.org](https://pytorch.org/get-started/locally/).

## Data layout and schema

The full dataset is not included. To make the data format and preprocessing path testable, the repository includes **only trajectory 1** at `sample_data/TrainData1.pth` (1,602 observations). This is a training trajectory, not a held-out test set, so it is suitable for inspecting the schema and trying preprocessing but not for reproducing the paper's test metrics. The sample file contains only the CEEMDAN components, ground-truth distances, and horizontal positions; unrelated legacy estimates and duplicate text columns are omitted. The other eight trajectories are not included.

For the complete dataset, place the files alongside this project in the layout below:

```text
visible_light/
├── data/
│   ├── raw/
│   │   ├── train_data/TrainData1.pth ... TrainData9.pth
│   │   └── data_with_position/Traindata/Traindata1.txt ... Traindata9.txt
│   └── processed/cwt_data_dual_with_pos/TrainData1.pth ... TrainData9.pth
└── vlp_dgfnet_project/
```

Each full-dataset raw `TrainData{i}.pth` file contains:

| Key | Expected shape | Meaning |
| --- | --- | --- |
| `signals` | `[N, 5, 1000]` | Five stored CEEMDAN components for each 0.5 s observation |
| `d_true` | `[N, 8]` | Ground-truth distances to the eight anchors, in meters |

Each corresponding text file has one row per observation. Columns 1033 and 1034 (one-based) contain the horizontal receiver coordinates in meters. The preprocessing script checks that row counts agree before writing features.

The released trajectory-1 sample contains the same `signals` and `d_true` fields plus a `positions` tensor of shape `[N, 2]`. When this field is present, preprocessing reads the position labels directly from the sample file and does not require a separate text file.

Each processed file must contain:

| Key | Expected shape | Meaning |
| --- | --- | --- |
| `cwt_images` | `[N, 2, 64, 1000]` | Log-magnitude CWT of the reconstructed waveform and the waveform with IMF1 removed |
| `labels` | `[N, 8]` | Anchor-to-receiver distances, in meters |
| `positions` | `[N, 2]` | Horizontal receiver coordinates, in meters |

LED ordering must be identical in the distance labels, the feature-generation pipeline, and `led_coords_m` in `config.json`.

## Preprocessing

`preprocess.py` starts from the stored five-component CEEMDAN output; it does not acquire waveforms or run CEEMDAN decomposition. For each observation it sums all five stored components for the raw stream, removes component 1 for the complementary stream, applies the Complex Morlet CWT (`cmor1.5-2.0`) with 64 scales, and applies `log(1 + |CWT|)`. The sampling interval is read from `sampling_hz` in the configuration (0.5 ms at 2 kHz).

To try preprocessing with the included trajectory-1 sample:

```powershell
python preprocess.py --trajectory 1 --input-dir sample_data --output-dir outputs/sample_preprocessed
```

For the full dataset, run one trajectory at a time:

```powershell
python preprocess.py --trajectory 1
```

By default, generated files are written to `outputs/preprocessed/`. To generate all nine files, repeat for trajectory IDs 1 through 9. Then set `data_dir` in `config.json` to the generated directory. The default training path already points to the paper's processed data directory, `../data/processed/cwt_data_dual_with_pos`.

Optional path arguments are available:

```powershell
python preprocess.py --trajectory 1 `
  --input-dir ..\data\raw\train_data `
  --position-dir ..\data\raw\data_with_position\Traindata `
  --output-dir outputs\preprocessed
```

The script refuses to overwrite an existing trajectory file unless `--overwrite` is supplied.

## Training and evaluation

From this project directory, run:

```powershell
python run.py --device auto --output outputs/full
```

`auto` uses CUDA when available and otherwise uses the CPU. Users choose the trajectory IDs for each split by editing `train_trajectories`, `val_trajectories`, and `test_trajectories` in `config.json`. The three lists must be nonempty, contain positive integer IDs, and be pairwise disjoint. The loader checks these conditions and reports an error if a requested trajectory file is missing. The configuration shipped here uses trajectories 1–7 for training, 8 for validation, and 9 for testing to match the split used for the paper's reported results. Changing the split defines a different experiment; its metrics should not be presented as reproductions of the paper's reported results.

With the paper-aligned configuration, the ranging model is trained for 300 epochs, with 50 MSE warm-up epochs followed by heteroscedastic Gaussian NLL, using AdamW (learning rate `1e-3`, weight decay `1e-4`, batch size 16). The best post-warm-up checkpoint is selected by validation ranging MAE. The positioning model is then trained for 150 epochs using Adam (learning rate `2e-3`, batch size 16), ReduceLROnPlateau scheduling, and gradient-norm clipping; its checkpoint is selected by validation mean position error. Top-K anchor selection uses `K=5`.

The ranging model applies feature-domain Gaussian perturbation and amplitude scaling during training, as described in the manuscript. These augmentations are disabled automatically during validation and inference because they are applied only while the model is in training mode.

The output directory contains:

- `ranging_best.pt`: best validation-selected ranging checkpoint.
- `graph_best.pt`: best validation-selected positioning checkpoint.
- `metrics.json`: split sizes, test metrics, parameter counts, device, and configuration used for the run.

The network inputs and labels use meters; reported MAE, RMSE, and mean position error in `metrics.json` are converted to centimeters.

## Configuration notes

`config.json` stores the eight LED coordinates and carrier frequencies used in the paper. The carrier frequencies document the acquisition setup; the neural network consumes the aggregate waveform's dual-channel CWT representation and predicts one distance and one uncertainty for each anchor. The IMU and barometer are not inputs to the positioning model.

The parameter counts and the reported edge latency depend on the software stack and hardware. Re-running training can produce small numerical differences due to device-specific kernels and nondeterministic operations.
