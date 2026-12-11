"""Train from the Kaggle-mounted Food-101 dataset."""

import csv
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class FoodImages(Dataset):
    def __init__(self, root, rows, classes, transform):
        self.root = root
        self.rows = rows
        self.indices = {label: index for index, label in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_id, label = self.rows[index]
        with Image.open(self.root / f"{image_id}.jpg") as image:
            return self.transform(image.convert("RGB")), self.indices[label]


def run_epoch(model, loader, optimizer=None):
    model.train(optimizer is not None)
    correct = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images = images.cuda(non_blocking=True, memory_format=torch.channels_last)
            labels = labels.cuda(non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.scaler.scale(loss).backward()
                optimizer.scaler.step(optimizer)
                optimizer.scaler.update()
            correct += (logits.detach().argmax(1) == labels).sum()
    torch.cuda.synchronize()
    return correct.item() / len(loader.dataset)


def fine_tune(network, loader, epochs, gpus):
    network.cuda().to(memory_format=torch.channels_last)
    model = nn.DataParallel(network, device_ids=list(range(gpus))) if gpus > 1 else network
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4)
    optimizer.scaler = torch.amp.GradScaler("cuda")
    started = time.perf_counter()
    timings = []
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        accuracy = run_epoch(model, loader, optimizer)
        timings.append(time.perf_counter() - epoch_start)
        print(f"GPUs={gpus} epoch={epoch + 1}/{epochs} seconds={timings[-1]:.2f} train_top1={accuracy:.4f}", flush=True)
    return model, timings, (time.perf_counter() - started) / 60


def locate_input(filename, dataset):
    slug = dataset.split("/")[-1]
    matches = [path for path in Path("/kaggle/input").rglob(filename) if slug in path.parts]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {filename} in {dataset}, found {len(matches)}")
    return matches[0]


def main(config, settings, split_dataset):
    gpus = torch.cuda.device_count()
    print(f"GPUs detected: {gpus}", flush=True)
    if gpus != 2:
        raise RuntimeError("Select the Kaggle GPU T4 x2 accelerator")
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = True

    slug = config["dataset"].split("/")[-1]
    roots = [path.parent.parent for path in Path("/kaggle/input").rglob("classes.txt")
             if slug in path.parts and path.parent.name == "meta"
             and (path.parent.parent / "images").is_dir()]
    if not roots:
        raise RuntimeError("Mount the Food-101 dataset with its meta and images directories")
    food = sorted(roots, key=lambda path: (-len(path.parts), str(path)))[0]
    print(f"Food-101 root: {food}", flush=True)
    classes = sorted((food / "meta/classes.txt").read_text().split())
    train_ids, test_ids, reserved = split_dataset(
        config["seed"], food, config["train_frac"], config["test_frac"]
    )
    if (len(classes), len(train_ids), len(test_ids), len(reserved)) != (101, 70700, 20200, 10100):
        raise RuntimeError("Unexpected Food-101 split sizes")

    output = Path("/kaggle/working")
    for name, ids in (("train.txt", train_ids), ("test.txt", test_ids)):
        (output / name).write_text("\n".join(ids))
    weights = models.ResNet50_Weights.IMAGENET1K_V2
    batch = settings["batch"]
    previous = None
    if batch:
        checkpoint = locate_input("model.pt", settings["checkpoint_dataset"])
        previous = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if previous["classes"] != classes or previous["metrics"]["student_id"] != config["student_id"]:
            raise ValueError("Checkpoint does not match this student and label set")

    network = models.resnet50(weights=None if previous else weights)
    network.fc = nn.Linear(network.fc.in_features, len(classes))
    train_labels = [(image_id, image_id.split("/")[0]) for image_id in train_ids]
    if previous:
        network.load_state_dict(previous["state_dict"])
        allowed = set(train_ids) | set(reserved)
        new_rows = {}
        with locate_input(batch + ".csv", settings["batch_dataset"]).open(newline="") as handle:
            for row in csv.DictReader(handle):
                image_id, label = row["image_id"], row["label"]
                if image_id not in allowed or label not in classes:
                    raise ValueError(f"Invalid batch entry or held-out test image: {image_id}")
                if image_id in new_rows and new_rows[image_id] != label:
                    raise ValueError(f"Conflicting labels for {image_id}")
                new_rows[image_id] = label
        if not new_rows:
            raise ValueError("Batch is empty")
        replay_pool = [row for row in train_labels if row[0] not in new_rows]
        replay = random.Random(f'{config["seed"]}:{batch}').sample(replay_pool, 30000)
        train_labels = list(new_rows.items()) + replay

    augment = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(weights.transforms().mean, weights.transforms().std),
    ])
    train_loader = DataLoader(FoodImages(food / "images", train_labels, classes, augment),
                              batch_size=128, shuffle=True, num_workers=4, pin_memory=True,
                              persistent_workers=True)
    test_labels = [(image_id, image_id.split("/")[0]) for image_id in test_ids]
    test_loader = DataLoader(FoodImages(food / "images", test_labels, classes, weights.transforms()),
                             batch_size=128, num_workers=4, pin_memory=True)
    benchmark = {}
    started = time.perf_counter()
    if not previous:
        probe = models.resnet50(weights=None)
        probe.fc = nn.Linear(probe.fc.in_features, len(classes))
        probe.load_state_dict(network.state_dict())
        probe_model, seconds, _ = fine_tune(probe, train_loader, 1, 1)
        benchmark["one_gpu_epoch_seconds"] = seconds[0]
        del probe_model, probe
        torch.cuda.empty_cache()

    model, seconds, minutes = fine_tune(network, train_loader, 5 if previous else 15, 2)
    accuracy = run_epoch(model, test_loader)
    if not previous:
        benchmark["two_gpu_epoch_seconds"] = seconds[0]
        benchmark["speedup"] = benchmark["one_gpu_epoch_seconds"] / seconds[0]
        (output / "speedup.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    metrics = {
        "accuracy": accuracy,
        "model_version": settings["version"],
        "trained_on_batch": batch or "none",
        "gpus": previous["metrics"]["gpus"] if previous else gpus,
        "train_minutes": previous["metrics"]["train_minutes"] if previous else round(minutes, 2),
        "student_id": config["student_id"],
    }
    torch.save({"state_dict": {k: v.cpu() for k, v in network.state_dict().items()},
                "classes": classes, "metrics": metrics}, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({**metrics, **benchmark, "run_minutes": (time.perf_counter() - started) / 60}),
          flush=True)


if __name__ == "__main__":
    raise SystemExit("Package this script with ci/stage_kaggle.py before submitting it to Kaggle")
