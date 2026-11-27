import torch

from src.models.model import KeywordCNN, count_parameters


def build_test_model():
    return KeywordCNN(
        n_mels=32, num_classes=10,
        conv1_filters=16, conv2_filters=32,
        kernel_size=3, dropout=0.3,
    )


def test_forward_pass_shape():
    model = build_test_model()
    dummy_input = torch.randn(4, 32, 32)  # (batch, n_mels, time_frames)

    output = model(dummy_input)

    assert output.shape == (4, 10)


def test_forward_pass_accepts_channel_dim():
    model = build_test_model()
    dummy_input = torch.randn(4, 1, 32, 32)  # already has channel dim

    output = model(dummy_input)

    assert output.shape == (4, 10)


def test_model_is_small():
    model = build_test_model()
    n_params = count_parameters(model)

    # keep the "small and swift" constraint honest
    assert n_params < 200_000
