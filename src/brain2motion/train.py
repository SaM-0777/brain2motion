from pathlib import Path
from typing import Literal
import logging

import torch
import tyro

from brain2motion.config import Args
from brain2motion.data import EEGDataset
from brain2motion.model import Model
from brain2motion.trainer import Trainer


def main(args: Args):
    torch.manual_seed(args.seed)
    # nwb_path = Path("data/sub-01_ses-3_sample.nwb")
    # train_dataset, train_data_io = load_dataset(data_path=nwb_path)
    train_dataset = EEGDataset(root="data")

    model = Model(args)
    
    trainer = Trainer(args=args, model=model)
    trainer.train(train_dataset=train_dataset)

    # print("Dataset size:", len(train_dataset))
    # X_t, Pos_t, Y_t = train_dataset[0]
    # print("Input:", X_t.shape, X_t.dtype)
    # print("Target:", Y_t.shape, Y_t.dtype)

    #train_data_io.close()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
