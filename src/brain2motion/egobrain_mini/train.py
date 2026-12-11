from pathlib import Path

import torch
import tyro

from brain2motion.egobrain_mini.config import Args
from brain2motion.egobrain_mini.data import load_dataset
from brain2motion.egobrain_mini.model import Model
from brain2motion.egobrain_mini.trainer import Trainer

DATA_ROOT = "data/EgoBrain-Mini"
STATS_PATH = Path("target_stats.json")

TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1


def main(args: Args):
    torch.manual_seed(args.seed)

    train_dataset, val_dataset, test_dataset = load_dataset(
        root=DATA_ROOT,
        train_split=TRAIN_SPLIT,
        val_split=VAL_SPLIT,
        test_split=TEST_SPLIT,
        seed=args.seed,
        stats_path=STATS_PATH,
        horizon=args.temporal_horizon
    )

    model = Model(args)
    parameters = sum(p.numel() for p in model.parameters())

    assert train_dataset is not None and val_dataset is not None
    
    #eeg, target, _ = train_dataset[0] # 1, 32, 200 ; 1, 200, 24

    print(
        f"train {len(train_dataset)} windows / {len(set(train_dataset.segment_ids()))} segments  "
        f"val {len(val_dataset)}  test {len(test_dataset)}"  # type: ignore
    )
    print(
        f"model {parameters:,} parameters  dim {args.dim}  blocks "
        f"{args.num_transformer_blocks}  batch {args.batch_size}  epochs {args.epochs}  "
        f"device {args.device}"
    )

    trainer = Trainer(args=args, model=model)
    best_val = trainer.train(train_dataset=train_dataset, val_dataset=val_dataset)

    print(
        f"best val mse {best_val:.4f}  checkpoints in {Path(args.checkpoint_dir).resolve()}"
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
