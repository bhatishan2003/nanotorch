import argparse
import numpy as np
from tqdm import tqdm
from sklearn.datasets import load_digits
from sklearn.utils import shuffle

from nanotorch.nn import Conv2DLayer, LinearLayer, MSELoss, BaseModel

from nanotorch.optimizer import (
    SGDOptimizer,
    SGDMomentumOptimizer,
    RMSPropOptimizer,
    AdamOptimizer,
    AdaGradOptimizer
)
from nanotorch.tensor import Tensor


# -------------------------------------------------
# CNN Model
# -------------------------------------------------
class CNNModel(BaseModel):
    def __init__(self, num_classes=10):
        # Input: (B, 1, 8, 8)
        self.conv1 = Conv2DLayer(1, 4, kernel_size=3)   # → (B, 4, 6, 6)

        # Flattened size = 4 * 6 * 6 = 144
        self.fc1 = LinearLayer(144, 64)
        self.fc2 = LinearLayer(64, num_classes)

    def forward(self, x):
        x = self.conv1(x).relu()

        # Flatten (differentiable reshape, keeps conv1 wired into the graph)
        B = x.shape()[0]
        x = x.reshape(B, -1)

        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x


# -------------------------------------------------
# Training function
# -------------------------------------------------
def train_model(
    optimizer_name="sgd",
    lr=1e-3,
    momentum=0.9,
    beta=0.9,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    epochs=50,
    batch_size=64,
    verbose=True
):
    # -------------------------------------------------
    # Data
    # -------------------------------------------------
    digits = load_digits()
    data_x = digits.images        # (N, 8, 8)
    data_y = digits.target        # (N,)

    # Normalize & add channel dim
    data_x = data_x / 16.0
    data_x = np.expand_dims(data_x, axis=1)  # (N, 1, 8, 8)

    num_classes = 10

    data_x, data_y = shuffle(data_x, data_y, random_state=0)
    split = int(len(data_x) * 0.8)
    X_train, y_train = data_x[:split], data_y[:split]
    X_test, y_test = data_x[split:], data_y[split:]

    # -------------------------------------------------
    # Model
    # -------------------------------------------------
    model = CNNModel(num_classes=num_classes)

    # -------------------------------------------------
    # Optimizer
    # -------------------------------------------------
    if optimizer_name == "sgd":
        optimizer = SGDOptimizer(model.parameters(), lr=lr)

    elif optimizer_name == "momentum":
        optimizer = SGDMomentumOptimizer(
            model.parameters(), lr=lr, momentum=momentum
        )

    elif optimizer_name == "rmsprop":
        optimizer = RMSPropOptimizer(
            model.parameters(), lr=lr, beta=beta, eps=eps
        )

    elif optimizer_name == "adam":
        optimizer = AdamOptimizer(
            model.parameters(),
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps
        )

    elif optimizer_name == "adagrad":
        optimizer = AdaGradOptimizer(
            model.parameters(), lr=lr, eps=eps
        )

    else:
        raise ValueError("Unsupported optimizer")

    # -------------------------------------------------
    # Training Loop
    # -------------------------------------------------
    epoch_losses = []

    for epoch in range(epochs):

        Xtr, ytr = shuffle(X_train, y_train, random_state=epoch)

        num_batches = len(Xtr) // batch_size
        if len(Xtr) % batch_size != 0:
            num_batches += 1

        epoch_loss = 0.0

        pbar = tqdm(
            range(num_batches),
            desc=f"Epoch {epoch+1}/{epochs}",
            disable=not verbose,
            leave=True
        )

        for i in pbar:
            start = i * batch_size
            end = (i + 1) * batch_size

            batch_x = Tensor(Xtr[start:end])

            # One-hot targets
            batch_y = np.zeros((len(ytr[start:end]), num_classes))
            batch_y[np.arange(len(batch_y)), ytr[start:end]] = 1
            batch_y = Tensor(batch_y)

            # Forward
            y_pred = model(batch_x)
            # MSE (not L1): one-hot regression under L1 has a trivial local
            # minimum at "predict all zeros" (avg abs error ~0.1 for 10
            # classes) that gradient descent finds easily without learning
            # anything discriminative; MSE's quadratic penalty pushes past it.
            loss = MSELoss()(batch_y, y_pred)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.data
            # refresh=False: see note in train_sydney_dataset.py -- avoids
            # forcing a frontend repaint on every batch.
            pbar.set_postfix(loss=f"{loss.data:.6f}", refresh=False)

        epoch_loss /= num_batches
        epoch_losses.append(epoch_loss)

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss:.4f}")

    return {
        "model": model,
        "losses": epoch_losses,
        "X_test": X_test,
        "y_test": y_test,
        "num_classes": num_classes,
    }


# -------------------------------------------------
# Main
# -------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nanotorch CNN Training")

    parser.add_argument("--optimizer", type=str, default="sgd",
                        choices=["sgd", "momentum", "rmsprop", "adam", "adagrad"])

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)

    args = parser.parse_args()

    train_model(
        optimizer_name=args.optimizer,
        lr=args.lr,
        momentum=args.momentum,
        beta=args.beta,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
