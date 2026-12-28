import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from albumentations.pytorch import ToTensorV2

from model.Y-KAN import Y-KAN


TRAIN_HLM_DIR = r"data\train\phi=0/"
TRAIN_AMP_DIR = r"data\train\phi=120/"
TRAIN_LABEL_DIR = r"data\train\phi=240/"

TEST_HLM_DIR = r"data\test\phi=0/"
TEST_AMP_DIR = r"data\phi=120/"
TEST_LABEL_DIR = r"data\phi=240/"

DEFAULT_OUTPUT_ROOT = r"data\no_tv_runs"

LEARNING_RATE = 1e-3
SCHEDULE = [500, 700]
BATCH_SIZE = 1
EPOCHS = 801
TV_WEIGHT = 1e-4

EXPERIMENTS = {
    "without_tv": {"pixel": False, "pg": True, "tv": False, "no_kan": False},
}

METRIC_KEYS = ["loss", "loss_Isp", "loss_TV1", "loss_TV2", "loss1_120", "loss1_240", "RMSE"]
LOG_FIELDS = (
    ["epoch", "learning_rate"]
    + [f"train_{key}" for key in METRIC_KEYS]
    + [f"test_{key}" for key in METRIC_KEYS]
    + ["test_inference_ms_mean", "test_inference_ms_std", "epoch_seconds"]
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def tv_loss(x):
    dh = torch.pow(x[:, :, :, 1:] - x[:, :, :, :-1], 2)
    dw = torch.pow(x[:, :, 1:, :] - x[:, :, :-1, :], 2)
    return torch.sum(dh[:, :, :-1] + dw[:, :, :, :-1])


def three_step_phase_shifting(I1, I2, I3):
    theta1 = torch.tensor(0.0, dtype=torch.float32, device=I1.device)
    theta2 = torch.tensor(2 * torch.pi / 3, dtype=torch.float32, device=I2.device)
    theta3 = torch.tensor(4 * torch.pi / 3, dtype=torch.float32, device=I3.device)

    c1_real = torch.cos(-theta3) - torch.cos(-theta2)
    c1_imag = torch.sin(-theta3) - torch.sin(-theta2)
    c2_real = torch.cos(-theta1) - torch.cos(-theta3)
    c2_imag = torch.sin(-theta1) - torch.sin(-theta3)
    c3_real = torch.cos(-theta2) - torch.cos(-theta1)
    c3_imag = torch.sin(-theta2) - torch.sin(-theta1)

    isp_real = I1 * c1_real + I2 * c2_real + I3 * c3_real
    isp_imag = I1 * c1_imag + I2 * c2_imag + I3 * c3_imag
    return isp_real, isp_imag


def get_samples(split):
    split_dirs = {
        "train": (TRAIN_HLM_DIR, TRAIN_AMP_DIR, TRAIN_LABEL_DIR),
        "test": (TEST_HLM_DIR, TEST_AMP_DIR, TEST_LABEL_DIR),
    }
    phase_dirs = [Path(path) for path in split_dirs[split]]
    file_maps = []
    for phase_dir in phase_dirs:
        files = {int(path.stem): path for path in phase_dir.glob("*.tif")}
        file_maps.append(files)
    common_ids = set.intersection(*(set(files) for files in file_maps))
    expected_ids = set(file_maps[0])
    if any(set(files) != expected_ids for files in file_maps[1:]):
        raise ValueError(f"The three phase-shifted directories do not contain identical file IDs: {split}")
    return [tuple(files[sample_id] for files in file_maps) for sample_id in sorted(common_ids)]


class TensorHoloDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform
        self.ids = [int(sample[0].stem) for sample in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        images = []
        for path in self.samples[index]:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Unable to read image: {path}")
            images.append(np.expand_dims(image, axis=2))
        cat = np.concatenate(images, axis=2)
        if self.transform is not None:
            cat = self.transform(image=cat)["image"]
        return cat[0:1], cat[1:2], cat[2:3]


def build_model(no_kan, device):
    net = UKAN_1to2(
        num_classes=1,
        input_channels=1,
        deep_supervision=False,
        img_size=512,
        patch_size=16,
        in_chans=3,
        embed_dims=[256, 320, 512],
        no_kan=no_kan,
        drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        depths=[1, 1, 1],
    )
    return net.to(device)


def timed_forward(net, inputs, device):
    if device.type == "cuda":
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        outputs = net(inputs)
        end_event.record()
        end_event.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
    else:
        start = time.perf_counter()
        outputs = net(inputs)
        elapsed_ms = (time.perf_counter() - start) * 1000
    return outputs, elapsed_ms


def compute_losses(outputs, inputs, targets, config):
    output_1, output_2 = outputs
    target_1, target_2 = targets
    real_output, imag_output = three_step_phase_shifting(inputs, output_1, output_2)
    real_target, imag_target = three_step_phase_shifting(inputs, target_1, target_2)

    criterion = nn.L1Loss()
    loss_1 = criterion(output_1, target_1)
    loss_2 = criterion(output_2, target_2)
    loss_real = criterion(real_output, real_target)
    loss_imag = criterion(imag_output, imag_target)
    loss_isp = loss_real + loss_imag
    loss_tv1 = TV_WEIGHT * tv_loss(output_1)
    loss_tv2 = TV_WEIGHT * tv_loss(output_2)

    phase_output = torch.angle(real_output + 1j * imag_output)
    phase_target = torch.angle(real_target + 1j * imag_target)
    error_std = torch.std(phase_output - phase_target)

    loss = torch.zeros((), device=inputs.device)
    if config["pixel"]:
        loss = loss + loss_1 + loss_2
    if config["pg"]:
        loss = loss + loss_isp
    if config["tv"]:
        loss = loss + loss_tv1 + loss_tv2

    return {
        "loss": loss,
        "loss_Isp": loss_isp,
        "loss_TV1": loss_tv1,
        "loss_TV2": loss_tv2,
        "loss1_120": loss_1,
        "loss1_240": loss_2,
        "RMSE": error_std,
    }


def save_prediction(path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = tensor.detach().cpu().numpy()[0, 0]
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Unable to save image: {path}")


def save_checkpoint(path, net, optimizer, epoch, experiment, global_step):
    state = {
        "epoch": epoch,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "experiment": experiment,
    }
    temporary_path = path.with_suffix(".tmp")
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def adjust_learning_rate(optimizer, epoch):
    learning_rate = LEARNING_RATE
    for milestone in SCHEDULE:
        learning_rate *= 0.1 if epoch >= milestone else 1.0
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate
    return learning_rate


def mean_metrics(records):
    return {key: float(np.mean([record[key] for record in records])) for key in METRIC_KEYS}


def train_one_epoch(net, loader, optimizer, device, config, epoch, output_dir, max_batches=None):
    net.train()
    records = []
    for batch_idx, (inputs, target_1, target_2) in enumerate(loader):
        inputs = inputs.to(device)
        target_1 = target_1.to(device)
        target_2 = target_2.to(device)

        outputs = net(inputs)
        metrics = compute_losses(outputs, inputs, (target_1, target_2), config)
        optimizer.zero_grad()
        metrics["loss"].backward()
        optimizer.step()

        records.append({key: float(value.detach().cpu()) for key, value in metrics.items()})
        if epoch % 100 == 0 and batch_idx == 0:
            save_prediction(output_dir / "results" / f"epoch_{epoch}" / "train" / "output120" / "1.tif", outputs[0])
            save_prediction(output_dir / "results" / f"epoch_{epoch}" / "train" / "output240" / "1.tif", outputs[1])
        if max_batches is not None and batch_idx + 1 >= max_batches:
            break
    if not records:
        raise RuntimeError("No training batches were processed")
    return mean_metrics(records)


def test_one_epoch(
    net,
    loader,
    device,
    config,
    epoch,
    output_dir,
    inference_writer,
    is_final,
    smoke_test,
    max_batches=None,
):
    records = []
    inference_times = []
    with torch.no_grad():
        for batch_idx, (inputs, target_1, target_2) in enumerate(loader):
            inputs = inputs.to(device)
            target_1 = target_1.to(device)
            target_2 = target_2.to(device)

            outputs, inference_ms = timed_forward(net, inputs, device)
            metrics = compute_losses(outputs, inputs, (target_1, target_2), config)
            records.append({key: float(value.detach().cpu()) for key, value in metrics.items()})
            inference_times.append(inference_ms)

            sample_id = loader.dataset.ids[batch_idx]
            if is_final or smoke_test:
                inference_writer.writerow({"epoch": epoch, "sample_id": sample_id, "inference_ms": inference_ms})
            if (is_final or epoch % 100 == 0 and batch_idx == 0) and not smoke_test:
                for phase, output in (("output120", outputs[0]), ("output240", outputs[1])):
                    save_prediction(
                        output_dir / "results" / f"epoch_{epoch}" / "test" / phase / f"{sample_id}.tif",
                        output,
                    )
            if max_batches is not None and batch_idx + 1 >= max_batches:
                break
    if not records:
        raise RuntimeError("No test batches were processed")
    return mean_metrics(records), inference_times


def open_csv(path, fields, resume):
    file = open(path, "a" if resume else "w", newline="", buffering=1)
    writer = csv.DictWriter(file, fieldnames=fields)
    if not resume or file.tell() == 0:
        writer.writeheader()
        file.flush()
    return file, writer


def main():
    args = parse_args()
    if args.epochs < 1 or args.smoke_batches < 1:
        raise ValueError("epochs and smoke-batches must be positive")
    config = EXPERIMENTS[args.experiment]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    if args.smoke_test:
        output_dir = args.output_root / "_smoke" / args.experiment
        epochs = 1
        max_train_batches = args.smoke_batches
        max_test_batches = args.smoke_batches
    else:
        output_dir = args.output_root / args.experiment
        epochs = args.epochs
        max_train_batches = None
        max_test_batches = None
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "tensorholo.pt"
    if not args.resume and not args.smoke_test and (checkpoint_path.exists() or (output_dir / "training_loss.csv").exists()):
        raise FileExistsError(f"Experiment already exists; use --resume or choose another output root: {output_dir}")

    train_dataset = TensorHoloDataset(
        get_samples("train"),
        A.Compose([A.CenterCrop(height=640, width=640), A.ToFloat(max_value=255.0), ToTensorV2()]),
    )
    test_dataset = TensorHoloDataset(
        get_samples("test"),
        A.Compose([A.CenterCrop(height=640, width=640), A.ToFloat(max_value=255.0), ToTensorV2()]),
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    net = build_model(config["no_kan"], device)
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8)
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if checkpoint.get("experiment") != args.experiment:
            raise ValueError("Checkpoint experiment does not match the requested experiment")
        net.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1

    run_config = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "loss_switches": config,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "parameters": sum(parameter.numel() for parameter in net.parameters()),
        "kan_linear_modules": sum(module.__class__.__name__ == "KANLinear" for module in net.modules()),
        "created_at": datetime.now().isoformat(),
    }
    if not args.resume:
        with open(output_dir / "config.json", "w", encoding="utf-8") as file:
            json.dump(run_config, file, ensure_ascii=False, indent=2)

    print(json.dumps(run_config, ensure_ascii=False), flush=True)
    log_file, log_writer = open_csv(output_dir / "training_loss.csv", LOG_FIELDS, args.resume and start_epoch > 0)
    inference_file, inference_writer = open_csv(
        output_dir / "inference_times.csv",
        ["epoch", "sample_id", "inference_ms"],
        args.resume and start_epoch > 0,
    )

    try:
        for epoch in range(start_epoch, epochs):
            epoch_start = time.perf_counter()
            learning_rate = adjust_learning_rate(optimizer, epoch)
            train_metrics = train_one_epoch(
                net, train_loader, optimizer, device, config, epoch, output_dir, max_train_batches
            )
            if not args.smoke_test and epoch % 100 == 0:
                save_checkpoint(
                    checkpoint_path,
                    net,
                    optimizer,
                    epoch,
                    args.experiment,
                    (epoch + 1) * len(train_dataset),
                )
            test_metrics, inference_times = test_one_epoch(
                net,
                test_loader,
                device,
                config,
                epoch,
                output_dir,
                inference_writer,
                is_final=epoch == epochs - 1,
                smoke_test=args.smoke_test,
                max_batches=max_test_batches,
            )
            row = {"epoch": epoch + 1, "learning_rate": learning_rate}
            row.update({f"train_{key}": value for key, value in train_metrics.items()})
            row.update({f"test_{key}": value for key, value in test_metrics.items()})
            row["test_inference_ms_mean"] = float(np.mean(inference_times))
            row["test_inference_ms_std"] = float(np.std(inference_times))
            row["epoch_seconds"] = time.perf_counter() - epoch_start
            log_writer.writerow(row)
            log_file.flush()
            inference_file.flush()

            if args.smoke_test or epoch % 10 == 0 or epoch == epochs - 1:
                print(
                    f"experiment={args.experiment} epoch={epoch + 1}/{epochs} "
                    f"train_loss={train_metrics['loss']:.8f} test_loss={test_metrics['loss']:.8f} "
                    f"inference_ms={row['test_inference_ms_mean']:.3f} "
                    f"epoch_seconds={row['epoch_seconds']:.2f}",
                    flush=True,
                )
    finally:
        log_file.close()
        inference_file.close()

    if not args.smoke_test and start_epoch < epochs:
        with open(output_dir / "completed.json", "w", encoding="utf-8") as file:
            json.dump({"final_epoch": epochs - 1, "completed_at": datetime.now().isoformat()}, file, indent=2)
    print(f"Finished {args.experiment}; output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
