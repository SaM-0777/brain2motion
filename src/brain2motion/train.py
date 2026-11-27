from pathlib import Path

import torch
import tyro

from brain2motion.config import Args
from brain2motion.data import load_dataset
from brain2motion.model import Model
from brain2motion.trainer import Trainer

DATA_ROOT = "data"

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
    )

    assert train_dataset, f"Unable to create train dataset"

    model = Model(args)

    trainer = Trainer(args=args, model=model)
    trainer.train(train_dataset=train_dataset)


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
