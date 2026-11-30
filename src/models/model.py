"""
A deliberately small CNN for keyword spotting on log-mel spectrograms.
~50k-150k parameters depending on params.yaml, so it trains in a couple of
minutes even on CPU.
"""
import torch
import torch.nn as nn


class KeywordCNN(nn.Module):
    def __init__(self, n_mels: int, num_classes: int, conv1_filters: int = 16,
                 conv2_filters: int = 32, conv3_filters: int = 64,
                 kernel_size: int = 3, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, conv1_filters, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(conv1_filters),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16

            nn.Conv2d(conv1_filters, conv2_filters, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(conv2_filters),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8

            nn.Conv2d(conv2_filters, conv3_filters, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(conv3_filters),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # global average pooling -> (B, conv3_filters, 1, 1)
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(conv3_filters, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_mels, time_frames) -> add channel dim -> (B, 1, n_mels, time_frames)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def build_model(params: dict) -> KeywordCNN:
    m = params["model"]
    return KeywordCNN(
        n_mels=params["features"]["n_mels"],
        num_classes=m["num_classes"],
        conv1_filters=m["conv1_filters"],
        conv2_filters=m["conv2_filters"],
        conv3_filters=m["conv3_filters"],
        kernel_size=m["kernel_size"],
        dropout=m["dropout"],
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # quick sanity check
    import yaml
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    model = build_model(params)
    dummy = torch.randn(4, params["features"]["n_mels"], 32)
    out = model(dummy)
    print("Output shape:", out.shape)
    print("Parameter count:", count_parameters(model))