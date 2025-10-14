import torch.nn as nn


class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.PReLU(),
            nn.Linear(128, 256),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.PReLU(),
        )
        self.classifier = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x, return_features=False):
        features = self.feature_extractor(x)
        if return_features:
            return features
        return self.classifier(features)
