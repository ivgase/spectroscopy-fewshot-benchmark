import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from torch.utils.data import DataLoader

from benchmark_support import fixed_support_indices
from datasets_fewshot import MixedDataset
from models.simclr import SpectralSimCLR, contrastive_loss, contrastive_views, prototype_predictions
from preprocessing import PreprocessNIR


DATASET_PATHS = {
    "TRIP": "data/TRIP",
    "Mango_y": "data/MangoDataset_by_year",
    "Mango_yr": "data/MangoDataset_by_year-region",
    "Soil_MIR": "data/SoilDataset_MIR",
    "Soil_NIR": "data/SoilDataset_NIR",
}


def training_spectra(dataset, historical_csv):
    spectra = []
    if historical_csv is not None:
        # The aggregate's wavelength grid is the CSV header. Missing bands
        # are omitted per spectrum before padding the minibatch.
        for frame in pd.read_csv(historical_csv, chunksize=2048, dtype=np.float32):
            for row in frame.to_numpy():
                values = row[np.isfinite(row)]
                if values.size:
                    spectra.append(torch.from_numpy(values))
        return spectra

    splits = pd.read_csv(dataset / "splits.csv")
    seen = set()
    for task in splits.loc[splits["split"].eq("train"), "task"].unique():
        for partition in ("X_supp.csv", "X_query.csv"):
            for frame in pd.read_csv(dataset / task / partition, index_col=0, chunksize=2048):
                # The same spectra may appear in several property tasks.
                wavelengths = tuple(frame.columns)
                for key, row in zip(pd.util.hash_pandas_object(frame, index=False), frame.to_numpy()):
                    identity = (wavelengths, int(key))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    values = row[np.isfinite(row)].astype(np.float32)
                    if values.size:
                        spectra.append(torch.from_numpy(values))
    return spectra


def pretrain(model, loader, args, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.schedule_epochs or args.epochs
    )
    mixed_precision = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=mixed_precision)
    model.train()
    for epoch in range(args.epochs):
        losses = []
        for views in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=mixed_precision):
                projected = model(views.to(device))
            loss = contrastive_loss(projected, args.temperature)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite contrastive loss in epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        if epoch >= 10:
            schedule.step()
        print(f"Epoch {epoch + 1}/{args.epochs}: contrastive loss {np.mean(losses):.6f}", flush=True)


@torch.no_grad()
def encode(model, spectra, device, batch_size):
    return torch.cat([model.encode(batch.to(device)).cpu() for batch in spectra.split(batch_size)])


def evaluate(model, dataset, args, device, seed, repeat):
    model.eval().requires_grad_(False)
    methods = ("mlp", "pr") if args.method == "both" else (args.method,)
    metrics, predictions = [], []
    random_state = np.random.RandomState(seed)
    for task in sorted(dataset, key=lambda task: task.name):
        if len(task.query_x) == 0:
            raise ValueError(f"{task.name}: the query partition is empty")
        support = fixed_support_indices(Path(task.path) / task.name, args.k_spt, len(task.support_x))
        support_features = encode(model, task.support_x[support], device, args.eval_batch_size)
        support_targets = task.support_y[support].flatten()
        query_features = encode(model, task.query_x, device, args.eval_batch_size)
        targets = task.query_y.flatten().numpy()

        for method in methods:
            if method == "mlp":
                model_name = "SimCLR+MLP"
                regressor = MLPRegressor(
                    hidden_layer_sizes=(100, 50), max_iter=10, random_state=random_state
                )
                regressor.fit(support_features.numpy(), support_targets.numpy())
                predicted = regressor.predict(query_features.numpy())
            else:
                model_name = "SimCLR+PR"
                predicted = torch.cat([
                    prototype_predictions(batch, support_features, support_targets, args.dist_temp)
                    for batch in query_features.split(args.eval_batch_size)
                ]).numpy()

            mse = mean_squared_error(targets, predicted)
            metrics.append({
                "model": model_name, "repeat": repeat, "task": task.name, "n_query": len(targets),
                "mse": mse, "mae": mean_absolute_error(targets, predicted),
                "rmse": np.sqrt(mse), "r2": r2_score(targets, predicted),
            })
            predictions.append(pd.DataFrame({
                "model": model_name, "repeat": repeat, "task": task.name,
                "idx": task.query_idx, "y_true": targets, "y_pred": predicted,
            }))
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def write_results(output, metrics, predictions):
    columns = ["mse", "mae", "rmse", "r2"]
    per_repeat = metrics.groupby(["model", "repeat"])[columns].mean()
    summary = per_repeat.groupby("model").mean()
    metrics.to_csv(output / "task_metrics.csv", index=False)
    predictions.to_csv(output / "predictions_test.csv", index=False)
    per_repeat.to_csv(output / "results_per_repeat.csv")
    summary.to_csv(output / "results.csv")

    for model, repeats in per_repeat.groupby(level="model", sort=False):
        method_dir = output / model.split("+", 1)[1]
        method_dir.mkdir(exist_ok=True)
        results = repeats.droplevel("model").rename_axis(None).add_suffix("_test")
        results.loc["mean"] = results.mean()
        results.to_csv(method_dir / "results.csv")
        for repeat, rows in predictions.loc[predictions["model"].eq(model)].groupby("repeat"):
            result = rows.set_index("idx")[["y_true", "y_pred", "task"]].rename(columns={"task": "name"})
            result.sort_index().to_csv(method_dir / f"predictions_test_{repeat}.csv")

    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser(description="Pretrain spectral SimCLR and evaluate frozen embeddings.")
    parser.add_argument("--dataset", default="TRIP", help="Benchmark name or generated data directory")
    parser.add_argument("--output", type=Path, default=Path("results/SimCLR"))
    parser.add_argument("--method", choices=("both", "mlp", "pr"), default="both")
    parser.add_argument("--load_weights", type=Path, help="Evaluate a saved SimCLR checkpoint")
    parser.add_argument("--pretrain-spectra", type=Path, help="Use a historical aggregate X_supp.csv")
    parser.add_argument("--epochs", type=int, help="Defaults to 2000 for TRIP and 200 otherwise")
    parser.add_argument("--schedule-epochs", type=int, help="Override the cosine schedule horizon")
    parser.add_argument("--lr", type=float, help="Defaults to 0.01538 for Mango_y and 0.001538 otherwise")
    parser.add_argument("--temperature", type=float, default=0.408952)
    parser.add_argument("--dist_temp", type=float, default=0.4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--k_spt", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.epochs = args.epochs if args.epochs is not None else (2000 if args.dataset == "TRIP" else 200)
    args.lr = args.lr if args.lr is not None else (0.01538 if args.dataset == "Mango_y" else 0.001538)
    if min(args.k_spt, args.epochs, args.eval_batch_size, args.repeats) < 1 or args.batch_size < 2:
        parser.error("counts must be positive and the contrastive batch size must be at least two")
    if not all(np.isfinite(value) and value > 0 for value in (args.lr, args.temperature, args.dist_temp)):
        parser.error("learning rate and temperatures must be positive and finite")
    if args.schedule_epochs is not None and args.schedule_epochs < args.epochs:
        parser.error("--schedule-epochs must be at least --epochs")
    if args.load_weights and args.pretrain_spectra:
        parser.error("--load_weights and --pretrain-spectra are mutually exclusive")
    if args.seed < 0 or args.seed + args.repeats > 2**32:
        parser.error("each repetition must have a seed in [0, 2**32)")

    path = Path(DATASET_PATHS.get(args.dataset, args.dataset))
    device = torch.device(args.device)
    # Historical SimCLR uses raw intensities and standardizes labels per task.
    dataset = MixedDataset(path=path, split="test", device="cpu",
                           preprocessor=PreprocessNIR(savgol=False, scale=False, scale_y=True))
    if not len(dataset):
        raise ValueError(f"{path}: no test tasks found")
    if args.load_weights:
        checkpoint = torch.load(args.load_weights, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        projection_dim = state["backbone.fc.2.weight"].shape[0]
    else:
        spectra = training_spectra(path, args.pretrain_spectra)
        if len(spectra) < 2:
            raise ValueError("SimCLR pretraining requires at least two spectra")
        batch_size = min(args.batch_size, len(spectra))
        projection_dim = 256

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    all_metrics, all_predictions = [], []
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        random.seed(seed)
        torch.manual_seed(seed)
        model = SpectralSimCLR(projection_dim).to(device)
        if args.load_weights:
            model.load_state_dict(state)
        else:
            loader = DataLoader(spectra, batch_size=batch_size, shuffle=True, drop_last=True,
                                collate_fn=contrastive_views)
            pretrain(model, loader, args, device)
            torch.save({"state_dict": model.state_dict(), "epoch": args.epochs, "arch": "resnet1d"},
                       args.output / f"model_{repeat}.pth")
        metrics, predictions = evaluate(model, dataset, args, device, seed, repeat)
        all_metrics.append(metrics)
        all_predictions.append(predictions)

    write_results(args.output, pd.concat(all_metrics, ignore_index=True),
                  pd.concat(all_predictions, ignore_index=True))


if __name__ == "__main__":
    main()
