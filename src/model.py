"""1D CNN that combines heartbeat shape with beat-to-beat timing."""

import torch
import torch.nn as nn

from config import BEAT_LENGTH


def conv_block(in_channels, out_channels, kernel_size):
    return [
        nn.Conv1d(in_channels, out_channels, kernel_size,
                  padding=kernel_size // 2, bias=False),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
    ]


class ECG1DCNN(nn.Module):

    def __init__(self, in_channels=1, num_rr_features=5, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            *conv_block(in_channels, 32, 7),
            nn.MaxPool1d(2),
            *conv_block(32, 64, 5),
            nn.MaxPool1d(2),
            *conv_block(64, 128, 3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.rr_features = nn.Sequential(
            nn.Linear(num_rr_features, 32),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, beats, rr):
        combined = torch.cat(
            [self.features(beats), self.rr_features(rr)], dim=1
        )
        return self.classifier(combined)


if __name__ == "__main__":
    model = ECG1DCNN()
    output = model(torch.randn(16, 1, BEAT_LENGTH), torch.randn(16, 5))
    print(model)
    print("Output shape:", tuple(output.shape))
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
