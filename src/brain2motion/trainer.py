import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brain2motion.config import Args
from brain2motion.data import AJILE12Dataset


class Trainer:
    def __init__(self, args: Args, model: nn.Module) -> None:
        self.model: nn.Module = model
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=args.learning_rate
        )
        self.criterion = nn.MSELoss()
        self.device = args.device
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.num_dataset_workers = args.num_dataset_workers

    def train(self, train_dataset: AJILE12Dataset):
        dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_dataset_workers,
        )

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0

            for x, electrode_positions, target in dataloader:
                print(x.shape)
                print(electrode_positions.shape)
                print(target.shape)
                
                print(electrode_positions)
                return
                # x = x.to(self.device, dtype=torch.float32)
                # target = target.to(self.device, dtype=torch.float32)
                #    self.optimizer.zero_grad(set_to_none=True)
                # prediction = self.model(x)
                # print(prediction.shape)
            #    loss = self.criterion(prediction, target)
            #    loss.backward()
            #    self.optimizer.step()
            #    epoch_loss += loss.item()

            # epoch_loss /= len(dataloader)
            # print(f"Epoch [{epoch + 1}/{self.epochs}] " f"Loss: {epoch_loss:.6f}")
