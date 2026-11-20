from pathlib import Path

import tyro
from brain2motion.config import Args
from brain2motion.data import load_dataset


def main(args: Args):
    nwb_path = Path("data/sub-01_ses-3_sample.nwb")
    train_dataset, train_io = load_dataset(data_path=nwb_path)

    print("Dataset size:", len(train_dataset))
    X_t, Y_t = train_dataset[0]
    print("Input:", X_t.shape, X_t.dtype)
    print("Target:", Y_t.shape, Y_t.dtype)

    train_io.close()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
