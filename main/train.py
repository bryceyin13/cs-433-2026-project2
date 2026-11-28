"""Train the VMR surface field with channel-zero SDF L1."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import yaml

from data.dataset import CachedShape, epoch_batch, partition_rows
from main.model import SurfaceField
from utils.paths import ROOT, TEMP, VMR_DATA, VMR_MANIFEST, project_output
from utils.randomness import inference_rng, seed_for


FIELDS = ("l1", "near_l1", "sign_accuracy")
LOG_FIELDS = ("step", *FIELDS, "lr", "tokens")


def learning_rate(step, train):
    warmup = train["warmup_steps"]
    if step <= warmup:
        return train["lr_start"] + (train["lr"] - train["lr_start"]) * (step - 1) / max(1, warmup - 1)
    progress = (step - warmup) / (train["steps"] - warmup)
    return train["lr_end"] + (train["lr"] - train["lr_end"]) * (1 + math.cos(math.pi * progress)) / 2


def token_count(step, model, settings):
    rng = np.random.Generator(np.random.PCG64(seed_for(settings["token_seed"], step, "token-count")))
    return int(rng.choice(model["tokens"], p=model["train_prob"]))


def seed_global(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def reduce_sum(values, world):
    if world > 1:
        dist.all_reduce(values)
    return values


def measure_prediction(prediction, target, distance, clip_value):
    error = (prediction - target).abs()
    near = distance.abs() < clip_value
    nonzero = distance.abs() > 1e-7
    correct_sign = (prediction > 0) == (distance > 0)
    return torch.stack((error.mean(), error[near].mean(), correct_sign[nonzero].float().mean()))


@torch.no_grad()
def evaluate(model, shapes, tokens, settings, device, world):
    totals = torch.zeros(len(FIELDS) + 1, dtype=torch.float64, device=device)
    for shape in shapes:
        cloud, points, target, distance = shape.sample(0, 0, full=True)
        seed = seed_for(settings["eval_seed"], shape.row["model"], "validation-dropout")
        with inference_rng(model, seed):
            prediction = model(cloud[None], points[None], tokens)[0]
        totals[:-1] += measure_prediction(prediction, target, distance, settings["clip_value"])
        totals[-1] += 1
    reduce_sum(totals, world)
    return (totals[:-1] / totals[-1]).tolist()


def save_weights(destination, model, step):
    destination = project_output(destination)
    with TemporaryDirectory(dir=TEMP) as staging:
        path = Path(staging) / "weights.pt"
        torch.save({"step": step, "model_state": model.state_dict()}, path)
        path.replace(destination)


def write_log(writer, event, step, values, lr, tokens):
    row = dict(step=step, **dict(zip(FIELDS, values)), lr=lr, tokens=tokens)
    writer.writerow(row)
    print(json.dumps(dict(event=event, **row)), flush=True)


def train_steps(config, manifest, data_root, output, rank, world, device, train_log, val_log):
    train = config["train"]
    model_config = config["model"]
    settings = manifest["settings"]
    seed_global(train["seed"])
    model = SurfaceField().to(device)
    distributed_model = (
        DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
        if world > 1 else model
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train["lr"], betas=tuple(train["betas"]), weight_decay=train["weight_decay"]
    )

    train_all = [row for row in manifest["models"] if row["split"] == "train"]
    val_all = [row for row in manifest["models"] if row["split"] == "val"]
    train_rows = partition_rows(train_all, rank, world)
    val_rows = partition_rows(val_all, rank, world)
    local_batch = train["global_batch"] // world
    steps_per_epoch = math.ceil(math.ceil(len(train_all) / world) / local_batch)
    # Padded epochs have equal lengths. Weight each rank by its owned fraction.
    rank_weight = world * len(train_rows) / len(train_all)
    shapes = {
        row["model"]: CachedShape(row, data_root, device, settings)
        for row in train_rows + val_rows
    }
    val_shapes = [shapes[row["model"]] for row in val_rows]
    seed_global(seed_for(train["seed"], rank, "training-rng"))
    model.train()
    sums = torch.zeros(len(FIELDS), dtype=torch.float64, device=device)
    window_count = 0
    best = float("inf")

    for step in range(1, train["steps"] + 1):
        epoch, batch_index = divmod(step - 1, steps_per_epoch)
        batch = epoch_batch(train_rows, epoch, batch_index, local_batch, steps_per_epoch, rank, settings)
        samples = [shapes[row["model"]].sample(epoch, draw) for row, draw in batch]
        cloud, points, target, distance = (torch.stack(values) for values in zip(*samples))
        tokens = token_count(step, model_config, settings)
        lr = learning_rate(step, train)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        prediction = distributed_model(cloud, points, tokens)
        loss = F.l1_loss(prediction, target)
        (loss * rank_weight).backward()
        optimizer.step()

        with torch.no_grad():
            sums += measure_prediction(prediction, target, distance, settings["clip_value"]) * rank_weight
        window_count += 1
        last_step = step == train["steps"]
        if step % train["log_every"] == 0 or last_step:
            values = reduce_sum(sums, world) / (world * window_count)
            if rank == 0:
                write_log(train_log, "train", step, values.tolist(), lr, tokens)
            sums.zero_()
            window_count = 0

        if step % train["eval_every"] == 0:
            tokens = model_config["test_tokens"]
            values = evaluate(model, val_shapes, tokens, settings, device, world)
            if rank == 0:
                write_log(val_log, "val", step, values, lr, tokens)
                if values[0] < best:
                    best = values[0]
                    save_weights(output / "best.pt", model, step)

        if rank == 0:
            retain = step % train["checkpoint_every"] == 0
            if step % train["save_every"] == 0 or retain or last_step:
                last = output / "last.pt"
                save_weights(last, model, step)
                if retain:
                    snapshot = project_output(output / "checkpoints" / f"step_{step:06d}.pt")
                    snapshot.unlink(missing_ok=True)
                    os.link(last, snapshot)


def run(config, manifest, data_root, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    torch.use_deterministic_algorithms(True)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")

    output = project_output(output)
    if rank == 0:
        TEMP.mkdir(exist_ok=True)
        project_output(output / "checkpoints").mkdir(parents=True, exist_ok=True)
        with project_output(output / "train_loss.csv").open("w", newline="") as train_stream, \
                project_output(output / "val_loss.csv").open("w", newline="") as val_stream:
            train_log = csv.DictWriter(train_stream, LOG_FIELDS)
            val_log = csv.DictWriter(val_stream, LOG_FIELDS)
            train_log.writeheader()
            val_log.writeheader()
            train_steps(config, manifest, data_root, output, rank, world, device, train_log, val_log)
    else:
        train_steps(config, manifest, data_root, output, rank, world, device, None, None)

    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=VMR_DATA)
    parser.add_argument("--manifest", type=Path, default=VMR_MANIFEST)
    parser.add_argument("--config", type=Path, default=ROOT / "main/config.yaml")
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text()), json.loads(args.manifest.read_text()), args.data_root, args.output)


if __name__ == "__main__":
    main()
