import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from tabadapt.benchmarks.simple_gan.discriminator import Discriminator
from tabadapt.benchmarks.simple_gan.generator import Generator


class SimpleGAN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        lr: float = 0.0002,
        weight_decay: float = 0,
        batch_size: int = 64,
        epochs: int = 250_000,
        scale_data: bool = False,
    ):
        super(SimpleGAN, self).__init__()
        self.input_dim: int = input_dim
        self.latent_dim: int = latent_dim
        self.lr: float = lr
        self.weight_decay: float = weight_decay
        self.batch_size: int = batch_size
        self.epochs: int = epochs
        self.scale_data: bool = scale_data

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = Generator(self.latent_dim, self.input_dim).to(self.device)
        self.gen_losses: list[float] = []
        self.discriminator = Discriminator(self.input_dim).to(self.device)
        self.disc_losses: list[float] = []
        self.criterion = nn.BCELoss()

        self.optimizer_g = optim.Adam(
            self.generator.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.optimizer_d = optim.Adam(
            self.discriminator.parameters(), lr=lr, weight_decay=weight_decay
        )

        self.scaler = StandardScaler()
        self.feature_names = []

    def fit(self, X: pd.DataFrame):
        self.feature_names = X.columns
        X = X.to_numpy()

        if self.scale_data:
            X = self.scaler.fit_transform(X)

        # Convert the data to a PyTorch tensor
        real_data = torch.FloatTensor(X).to(self.device)

        # Training loop
        for epoch in (pbar := tqdm(range(self.epochs), unit=" epochs")):
            # Train discriminator
            self.optimizer_d.zero_grad()

            # Real data
            real_batch = real_data[
                torch.randint(0, real_data.size(0), (self.batch_size,))
            ]
            real_labels = torch.ones(self.batch_size, 1).to(self.device)
            real_labels *= 0.9  # Label smoothing
            real_labels += 0.1 * torch.rand(self.batch_size, 1).to(
                self.device
            )  # Noisy Labels
            real_output = self.discriminator(real_batch)
            loss_real = self.criterion(real_output, real_labels)

            # Fake data
            noise = torch.randn(self.batch_size, self.latent_dim).to(self.device)
            fake_data = self.generator(noise)
            fake_labels = torch.zeros(self.batch_size, 1).to(self.device)
            fake_labels += 0.1 * torch.rand(self.batch_size, 1).to(
                self.device
            )  # Noisy Labels
            fake_output = self.discriminator(fake_data.detach())
            loss_fake = self.criterion(fake_output, fake_labels)

            # Combine losses
            loss_d = loss_real + loss_fake
            loss_d.backward()
            self.optimizer_d.step()

            # Train generator
            self.optimizer_g.zero_grad()

            real_features = self.discriminator(real_data, return_features=True)
            fake_features = self.discriminator(fake_data, return_features=True)
            loss_feature_matching = torch.mean(
                (real_features.mean(0) - fake_features.mean(0)) ** 2
            )

            fake_output = self.discriminator(fake_data)
            loss_g = self.criterion(fake_output, real_labels) + loss_feature_matching
            loss_g.backward()
            self.optimizer_g.step()

            if (epoch + 1) % 1_000 == 0:
                pbar.set_postfix_str(
                    s=f"Loss D: {loss_d.item():.4f}, Loss G: {loss_g.item():.4f}"
                )

            self.gen_losses.append(loss_g.item())
            self.disc_losses.append(loss_d.item())

    def generate_synthetic_data(self, num_samples: int) -> np.ndarray:
        # Set the model to evaluation mode
        self.generator.eval()

        # Generate synthetic data with no gradient tracking
        with torch.no_grad():
            noise = torch.randn(num_samples, self.latent_dim).to(self.device)
            synthetic_data = self.generator(noise).detach().cpu().numpy()
        return synthetic_data

    def save_model(self, folder: str):
        folder: Path = Path(folder)
        model_path = folder / "model.pt"
        torch.save(self.state_dict(), model_path)
        with open(folder / "scaler.pkl", "wb") as f_scaler:
            pickle.dump(self.scaler, f_scaler)
        with open(folder / "losses.pkl", "wb") as f_losses:
            pickle.dump([self.gen_losses, self.disc_losses], f_losses)

    def load_model(self, folder: str):
        folder: Path = Path(folder)
        self.load_state_dict(torch.load(folder / "model.pt"))
        self.eval()

        with open(folder / "scaler.pkl", "rb") as f_scaler:
            self.scaler = pickle.load(f_scaler)
        with open(folder / "losses.pkl", "rb") as f_losses:
            gen_losses, disc_losses = pickle.load(f_losses)
            self.gen_losses = gen_losses
            self.disc_losses = disc_losses
