import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--kernel", required=True)
parser.add_argument("--version", required=True)
parser.add_argument("--batch")
parser.add_argument("--batch-dataset")
parser.add_argument("--checkpoint-dataset")
args = parser.parse_args()
if args.batch and not (args.batch_dataset and args.checkpoint_dataset):
    parser.error("Retraining requires both private datasets")

config = json.loads((ROOT / "config/FA23-BCS-001-1.json").read_text())
metadata = json.loads((ROOT / "kaggle/kernel-metadata.json").read_text())
metadata["id"] = args.kernel
metadata["title"] = args.kernel.split("/", 1)[1].replace("-", " ").title()
if args.batch:
    metadata["dataset_sources"] += [args.batch_dataset, args.checkpoint_dataset]

settings = {
    "batch": args.batch,
    "version": args.version,
    "batch_dataset": args.batch_dataset,
    "checkpoint_dataset": args.checkpoint_dataset,
}
split_code = (ROOT / "split.py").read_text().split('if __name__ == "__main__":', 1)[0]
train_code = (ROOT / "kaggle/train.py").read_text().split('if __name__ == "__main__":', 1)[0]
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "train.py").write_text(
    train_code + split_code + f"\nmain({config!r}, {settings!r}, split)\n"
)
(args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
