from pathlib import Path

import torch
import tyro

from brain2motion.humancoin.config import Args
from brain2motion.humancoin.data import load_dataset
from brain2motion.humancoin.trainer import Trainer
from brain2motion.humancoin.model import Model

DATA_ROOT = "data/HumanCOIN"
STATS_PATH = Path("humancoin_target_stats.json")

TRAIN_SPLIT = 1.0
VAL_SPLIT = 0.0
TEST_SPLIT = 0.0


def main(args: Args):
    torch.manual_seed(args.seed)

    train_dataset, val_dataset, test_dataset = load_dataset(
        root=DATA_ROOT,
        train_split=TRAIN_SPLIT,
        val_split=VAL_SPLIT,
        test_split=TEST_SPLIT,
        seed=args.seed,
        stats_path=str(STATS_PATH),
    )

    model = Model(args=args)
    parameters = sum(p.numel() for p in model.parameters())

    assert train_dataset is not None

    trainer = Trainer(args, model)
    best_val = trainer.train(trian_dataset=train_dataset, val_dataset=val_dataset)


if __name__ == "__main__":
    main(tyro.cli(Args))
