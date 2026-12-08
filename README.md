# A Task-Oriented Few-Shot Spectroscopy Benchmark: Empirical Evaluation of Meta-Learning Approaches
A unified, task-oriented benchmark for few-shot regression in NIR/MIR spectroscopy, providing standardized preprocessing, task definitions, and reference implementations for transfer learning and meta-learning methods.

## Installation

From the repository root, activate a Python environment and install the
dependencies for data preparation and training.

```bash
python -m pip install numpy pandas scipy requests tqdm openpyxl torch scikit-learn tensorboard matplotlib
```

## Dataset Generation

To generate the complete benchmark dataset, follow these steps in order:

### 1. Download raw data

Run the `fetch_data.py` script to download all original datasets from their public sources:

```bash
python fetch_data.py
```

This script will automatically download the following datasets:
- **Mango**: Mango quality prediction data
- **Melamine**: Melamine-formaldehyde resin dataset
- **Corn**: Corn properties (moisture, oil, protein, starch)
- **Diesel**: Diesel properties (BP50, CN, density, flash point, freeze point, total content, viscosity)
- **Eggs**: Eggs dataset
- **Wheat kernel**: Wheat kernel dataset
- **CGL**: CGL NIR dataset
- **NIR Shootout 2002**: NIR Shootout 2002 dataset
- **OSSL**: Open Soil Spectral Library (MIR and NIR soil data)

Files will be saved in the `data_tmp/` directory. Some compressed files (.zip, .gz) are automatically decompressed. Failed or incomplete downloads do not replace existing destination files.

### Download and prepare only openly licensed sources

Run these commands from the repository root:

```bash
# Preview selection, licenses and source URLs without downloading or writing files
python fetch_data.py --open-only --dry-run

python fetch_data.py --open-only
python transform_soil_data.py
python generate_partitions.py --open-only
```

This includes **Mango, Melamine, Eggs, Wheat Kernel and OSSL** and excludes
**Diesel, Corn, CGL and NIR Shootout**. “Open” means a reviewed open license
allowing commercial reuse subject to its conditions, including attribution;
it does not mean license-free. See [dataset licenses and source evidence](DATA_LICENSES.md).

Raw files still go to `data_tmp/`. Existing raw files are not removed by the
filter. Partition generation applies the same selection even when excluded raw
files are present. OSSL transformation uses L0; both original OSSL downloads are
retained for compatibility.

Open-only partitions default to `data_open/`, and TRIP's `splits.csv` contains only
selected tasks with their original split assignments. The output directory must
be empty to prevent mixing previous tasks; choose a new directory for a rerun:

```bash
python generate_partitions.py --open-only --output-dir data_open_run2
# A single eligible dataset can also be prepared in a fresh directory
python generate_partitions.py --open-only --dataset eggs --output-dir data_open_eggs
# Training accepts the generated dataset path
python train_protonet.py --dataset data_open/TRIP
```

An excluded `--dataset` combined with `--open-only` is an error. `--cleanup` is
available only for a complete, unfiltered run, since the shared raw directory
may contain unprocessed datasets. Missing required input files cause a nonzero
exit status. The filtered dataset is a **reduced benchmark**, not a reproduction
of the complete benchmark's results or sample counts.

Without `--open-only`, the scripts continue to select all sources and generate
partitions in `data/` by default.

### 2. Transform soil data

OSSL soil data requires special processing. Run:

```bash
python transform_soil_data.py
```

This script:
- Reads the raw OSSL data (`data_tmp/ossl_all_L0_v1.2.csv`)
- Applies transformations and mappings defined in `data_base/`
- Generates two clean datasets:
  - `data_tmp/soil_data_transformed_nir.csv` (NIR soil data)
  - `data_tmp/soil_data_transformed_mir.csv` (MIR soil data)

### 3. Generate partitions

Finally, generate the benchmark task splits and each task's support and query
partitions.

```bash
python generate_partitions.py
```

This script:
- Reads the predefined partition indices from `data_base/`
- Processes all downloaded datasets
- Generates only tasks listed in each benchmark `splits.csv` (185 Soil NIR and
  704 Soil MIR tasks); discarded candidate index directories are ignored
- Generates the final partitions in the `data/` directory
- Creates for each task the following files:
  - `X_supp.csv`: Support spectra
  - `y_supp.csv`: Support labels
  - `X_query.csv`: Query spectra
  - `y_query.csv`: Query labels

Optionally, you can process only a specific dataset:

```bash
python generate_partitions.py --dataset soil_mir --verbose
```

Available datasets: `diesel`, `corn`, `melamine`, `eggs`, `soil_nir`, `soil_mir`, `mango`, `cgl`, `shootout`, `wheat`.

---

## Training Models

This benchmark includes seven reference methods. They accept the following
dataset names or a path to a generated benchmark directory.

| Dataset Name | Path | Description |
|--------------|------|-------------|
| `TRIP` | data/TRIP | Mixed spectroscopy benchmark (default) |
| `Mango_y` | data/MangoDataset_by_year | Mango dataset split by year |
| `Mango_yr` | data/MangoDataset_by_year-region | Mango dataset split by year-region |
| `Soil_MIR` | data/SoilDataset_MIR | Soil MIR spectroscopy |
| `Soil_NIR` | data/SoilDataset_NIR | Soil NIR spectroscopy |

### Evaluation protocol

The full-query protocol adapts or conditions on a fixed support subset and
computes test metrics on the entire query partition of each test task. Each
task contributes equally to the reported mean. Target values are standardized
using the task's support partition.

All methods use the same fixed support order when pointed at the same data and
given the same support budget. They read historical
`fixed_val_support_<shots>shots.csv` files when present. On freshly generated
data they select the support deterministically from the task name, independent
of run order and training seed. Evaluation does not write fixed-index files
into the dataset. For comparisons with archived results, use the historical
partitions and fixed support files from those runs.

### MAML (Model-Agnostic Meta-Learning)

```bash
python train_maml.py \
    --dataset TRIP \
    --episodes 50000 \
    --update_lr 0.1 \
    --meta_lr 0.001 \
    --update_step 5 \
    --update_step_test 10 \
    --k_spt 25 \
    --k_qry 25 \
    --second_order \
    --savgol \
    --output results/MAML
```

**Key parameters:**
- `--update_lr`: Inner loop learning rate (task adaptation)
- `--meta_lr`: Outer loop learning rate (meta-optimization)
- `--update_step`: Inner loop steps during training
- `--update_step_test`: Inner loop steps at test time
- `--second_order`: Enable second-order gradients (full MAML)
- `--savgol`: Apply Savitzky-Golay preprocessing

### ProtoNet (Prototypical Networks)

```bash
python train_protonet.py \
    --dataset TRIP \
    --episodes 5000 \
    --lr 0.005 \
    --k_spt 25 \
    --k_qry 25 \
    --embedding after \
    --savgol \
    --output results/ProtoNet
```

**Key parameters:**
- `--lr`: Learning rate for encoder training
- `--embedding`: Embedding layer for prototype computation (`after` or `before`)
- `--dist_temp`: Temperature for distance-based weighting

### Fine-Tuning (FT)

```bash
python train_tf.py \
    --dataset TRIP \
    --epochs 500 \
    --lr 0.09 \
    --lr_adapt 0.09 \
    --epochs_adapt 10 \
    --k_spt 25 \
    --k_qry 25 \
    --output results/FT
```

**Key parameters:**
- `--epochs`: Number of pretraining epochs
- `--lr`: Learning rate for pretraining
- `--lr_adapt`: Learning rate for test-time adaptation
- `--epochs_adapt`: Number of adaptation epochs at test time

### SNAIL (Simple Neural Attentive Meta-Learner)

```bash
python train_snail.py \
    --dataset TRIP \
    --epochs 10000 \
    --lr 0.0001 \
    --shots 25 \
    --shots_test 25 \
    --full_query \
    --cuda \
    --exp results/SNAIL
```

**Key parameters:**
- `--epochs`: Number of training epochs
- `--shots`: Support samples during training
- `--shots_test`: Support samples at test time
- `--full_query`: Evaluate every query in each test task, as in the corrected thesis protocol. The support stays fixed and each query forms its own episode. `--eval_batch_size` controls how many episodes are evaluated at once.
- `--model_weights`: Evaluate a saved checkpoint without retraining. Set `--shots` to the support size used to train the checkpoint because it determines the temporal network architecture.
- `--seed`: Set the seed for the first repetition. Later repetitions increment it and save separate checkpoints.
- `--cuda`: Run on a CUDA GPU. Omit it to run SNAIL on CPU.

Omit `--full_query` to use the original sampled-query protocol and set
`--queries_test` to the number of queries to sample.

### SimCLR+MLP and SimCLR+PR

```bash
python train_simclr.py --dataset TRIP --k_spt 25 --repeats 3 --output results/SimCLR
```

When training from scratch, each repetition pretrains one ResNet1D encoder on
two augmented views of each spectrum and shares that checkpoint between the
two methods. SimCLR operates on raw spectra, following the original
implementation. SimCLR+MLP fits a
scikit-learn MLP with hidden layers of 100 and 50 units for ten iterations on
each task's support embeddings. SimCLR+PR uses a softmax over negative Euclidean
distances at temperature 0.4 to combine the support labels. Both use the full
query partition and standardize the labels using the task's support partition.
Use `--method mlp` or `--method pr` for one variant. Each repetition increments
`--seed` for model training and augmentation. The support selection stays
fixed.

The default pretraining pool uses unlabeled spectra from the tasks marked
`train` in `splits.csv`. If you have the original aggregate spectra,
`--pretrain-spectra /path/to/X_supp.csv` uses that pool instead. `--epochs`
defaults to 2000 for the TRIP alias and 200 otherwise. `--lr` defaults to
0.001538, or 0.01538 for `Mango_y`. Set these explicitly when passing a custom
path. For the historical Mango schedules, use `--schedule-epochs 1000` for Year
or `--schedule-epochs 500` for Year-Region. The generated benchmark partitions
and the historical aggregate pools are distinct inputs.

To evaluate a historical or newly trained checkpoint, pass it with
`--load_weights`. With this option, repeated evaluations reuse that encoder.
Different seeds can change the MLP fit, while PR is deterministic for the same
encoder and support set.

```bash
python train_simclr.py --dataset Mango_y --load_weights /path/to/checkpoint_0200.pth.tar \
    --k_spt 25 --output results/SimCLR-Mango
```

SimCLR writes combined results and task-level metrics at the output root. The
`MLP/` and `PR/` subdirectories also provide `predictions_test_<repeat>.csv`
and `results.csv` in the existing benchmark format. Both variants evaluate
the dataset passed with `--dataset`. The historical SimCLR+PR script used
TRIP as its evaluation path even when another dataset was requested. Results
for other datasets can therefore differ from the historical reports.

### Base (Individual Training)

Trains a model from scratch on each test task (no meta-learning):

```bash
python train_individual.py \
    --dataset TRIP \
    --epochs 10 \
    --lr 0.00001 \
    --k_spt 25 \
    --k_qry 25 \
    --output results/Base
```

### Common Parameters for Individual, Fine-Tuning, MAML and ProtoNet

These scripts share the following parameters:

| Parameter | Description |
|-----------|-------------|
| `--dataset` | Dataset name or path |
| `--k_spt` | Number of support samples per task |
| `--k_qry` | Query subset size for episodic training or intermediate evaluation. Final test metrics use the full query partition. |
| `--repeats` | Number of experiment repetitions |
| `--output` | Output directory for results |
| `--load_weights` | Path to pretrained weights (optional) |

### Running All Models

The convenience script starts new training runs for all seven methods on TRIP
with 25 support examples and three repetitions. Run it from the repository
root with your Python environment active. You can override `DATASET`,
`REPEATS` and `OUTPUT_DIR` in the shell. To evaluate historical checkpoints,
use the original partitions and the corresponding evaluation options.

```bash
sbatch run_all_models.sh
```

Or run directly:

```bash
bash run_all_models.sh
```

---

## Offline checks

With `pandas`, `numpy`, `scipy`, `requests`, `tqdm` and `openpyxl` installed:

```bash
python -m unittest discover -s tests -v
```

Tests mock network responses and use temporary synthetic inputs. Install
`torch` and `scikit-learn` to include the full-query evaluation checks.
