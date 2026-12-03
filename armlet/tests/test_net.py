import pytest
import torch

from armlet.utils.net import (
    MLP,
    LogRegression,
    SVM,
    ResNet18,
    VGG11,
    PurchaseMLP,
    EuroSATVGG11,
    EuroSATResNet20,
    M18,
    AudioCNN,
)


NUM_CLASSES = [2, 10]
BATCH_SIZE = [64, 128]
INPUT_SIZE_TAB = [20, 73]
INPUT_SIZE_IMG = [32, 64]
NUM_CHANNELS = 3
DROPRATE = [0, 0.5]
NUM_SAMPLES_AUDIO = [16000, 32000]
N_MELS = [64, 128]


@pytest.mark.parametrize(
    "input_size, num_classes, batch_size",
    list(zip(INPUT_SIZE_TAB, NUM_CLASSES, BATCH_SIZE)),
)
def test_mlp(input_size, num_classes, batch_size):
    model = MLP(input_size, num_classes, hidden_sizes=[64, 32])
    size = (batch_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size",
    list(zip(INPUT_SIZE_TAB, NUM_CLASSES, BATCH_SIZE)),
)
def test_log_regression(input_size, num_classes, batch_size):
    model = LogRegression(input_size, num_classes)
    size = (batch_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size",
    list(zip(INPUT_SIZE_TAB, NUM_CLASSES, BATCH_SIZE)),
)
def test_svm(input_size, num_classes, batch_size):
    model = SVM(input_size, num_classes)
    size = (batch_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size",
    list(zip(INPUT_SIZE_IMG, NUM_CLASSES, BATCH_SIZE)),
)
def test_resnet18(input_size, num_classes, batch_size):
    model = ResNet18(input_size, num_classes)
    size = (batch_size, NUM_CHANNELS, input_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size",
    list(zip(INPUT_SIZE_IMG, NUM_CLASSES, BATCH_SIZE)),
)
def test_vgg11(input_size, num_classes, batch_size):
    model = VGG11(input_size, num_classes)
    size = (batch_size, NUM_CHANNELS, input_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size, droprate",
    list(zip(INPUT_SIZE_TAB, NUM_CLASSES, BATCH_SIZE, DROPRATE)),
)
def test_purchase_mlp(input_size, num_classes, batch_size, droprate):
    hidden_sizes = [1024, 512, 256, 128]
    model = PurchaseMLP(input_size, num_classes, hidden_sizes, droprate)
    size = (batch_size, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "num_classes, batch_size",
    list(zip(NUM_CLASSES, BATCH_SIZE)),
)
def test_eurosat_vgg11(num_classes, batch_size):
    eurosat_input_size = 64
    model = EuroSATVGG11(num_classes, linear_size=2048, group_norm_groups=4)
    size = (batch_size, NUM_CHANNELS, eurosat_input_size, eurosat_input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "num_classes, batch_size",
    list(zip(NUM_CLASSES, BATCH_SIZE)),
)
def test_eurosat_resnet20(num_classes, batch_size):
    eurosat_input_size = 64
    model = EuroSATResNet20(num_classes, fc_size=256)
    size = (batch_size, NUM_CHANNELS, eurosat_input_size, eurosat_input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "num_samples, num_classes, batch_size",
    list(zip(NUM_SAMPLES_AUDIO, NUM_CLASSES, BATCH_SIZE)),
)
def test_m18(num_samples, num_classes, batch_size):
    model = M18(num_classes=num_classes)
    size = (batch_size, 1, num_samples)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

@pytest.mark.parametrize(
    "input_size, num_classes, batch_size, n_mels, dropout",
    list(zip(INPUT_SIZE_IMG, NUM_CLASSES, BATCH_SIZE, N_MELS, DROPRATE)),
)
def test_audiocnn(input_size, num_classes, batch_size, n_mels, dropout):
    model = AudioCNN(num_classes=num_classes, n_mels=n_mels, dropout=dropout)
    size = (batch_size, 1, n_mels, input_size)
    x = torch.randn(size)
    y = model(x)
    assert y.shape == (batch_size, num_classes)

