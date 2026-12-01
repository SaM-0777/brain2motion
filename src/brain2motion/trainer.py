import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brain2motion.config import Args
from brain2motion.data import EEGDataset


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

    def train(self, train_dataset: EEGDataset):
        dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_dataset_workers,
        )

        self.model.to(device=self.device)

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0

            for signals, targets, _ in dataloader:
                signals = signals.to(self.device, dtype=torch.float32)
                targets = targets.to(self.device, dtype=torch.float32)
                #print(signals.shape)
                pred, _ = self.model(eeg_signals=signals, targets=targets)
                #print(pred.shape)
                # print(signals.shape)

                # print(target.detach().mean())
                # print(target.detach().std())
                # print(target.detach().min())
                # print(target.detach().max())
                # print(target.shape)
                return
                ## print(electrode_positions.shape)
                # print(target.shape)
                # print(target.detach().mean())
                # print(target.detach().std())
                # print(target.detach().min())
                # print(target.detach().max())
                # self.optimizer.zero_grad(set_to_none=True)
                # prediction = self.model(
                #    signals=signals, positions=electrode_positions, delta_pose=target
                # )
                # print(prediction.shape)
                # print(prediction.std().item())

                # loss = self.criterion(prediction, target)
                # loss.backward()
                # self.optimizer.step()
                # epoch_loss += loss.item()
                #return

            # epoch_loss /= len(dataloader)
            # print(f"Epoch [{epoch + 1}/{self.epochs}] " f"Loss: {epoch_loss:.6f}")
