import math

import numpy as np

from .tensor import Tensor


# -------------------------------------------------
# Gradient Clipping Utilities
# -------------------------------------------------
def clip_grad_norm_(parameters, max_norm, norm_type=2.0):
    """
    Clip gradients in-place so that their total norm does not exceed max_norm.

    parameters: list of Tensor parameters (a single Tensor is also accepted)
    max_norm: maximum allowed gradient norm
    norm_type: order of the norm (use float("inf") for the infinity norm)

    Returns the total norm of the gradients before clipping.
    """
    if isinstance(parameters, Tensor):
        parameters = [parameters]

    if max_norm < 0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")

    norm_type = float(norm_type)
    if norm_type <= 0 and not math.isinf(norm_type):
        raise ValueError(f"norm_type must be positive or inf, got {norm_type}")

    parameters = [p for p in parameters if p.grad is not None]
    if not parameters:
        return 0.0

    if math.isinf(norm_type):
        total_norm = max(float(np.max(np.abs(p.grad))) for p in parameters)
    else:
        total_norm = sum(
            float(np.sum(np.abs(p.grad) ** norm_type)) for p in parameters
        ) ** (1.0 / norm_type)

    # Small epsilon avoids division by zero for all-zero gradients.
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in parameters:
            p.grad *= clip_coef

    return total_norm


def clip_grad_value_(parameters, clip_value):
    """
    Clip every gradient element in-place to the range [-clip_value, clip_value].

    parameters: list of Tensor parameters (a single Tensor is also accepted)
    clip_value: maximum absolute value for each gradient element
    """
    if isinstance(parameters, Tensor):
        parameters = [parameters]

    if clip_value < 0:
        raise ValueError(f"clip_value must be non-negative, got {clip_value}")

    for p in parameters:
        if p.grad is None:
            continue
        np.clip(p.grad, -clip_value, clip_value, out=p.grad)

# -------------------------------------------------
# SGD Optimizer (Vanilla)
# -------------------------------------------------
class SGDOptimizer:
    def __init__(self, parameters, lr=0.01):
        """
        parameters: list of Tensor parameters
        lr: learning rate
        """
        self.parameters = parameters
        self.lr = lr

    def step(self):
        """
        Update all parameters using vanilla SGD
        """
        for p in self.parameters:
            if p.grad is None:
                continue

            assert p.data.shape == p.grad.shape, (
                f"Gradient shape mismatch: "
                f"{p.data.shape} vs {p.grad.shape}"
            )

            # SGD update rule
            p.data -= self.lr * p.grad

    def zero_grad(self):
        """
        Reset gradients to zero
        """
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)


# -------------------------------------------------
# SGD with Momentum Optimizer
# -------------------------------------------------
class SGDMomentumOptimizer:
    def __init__(self, parameters, lr=0.01, momentum=0.9):
        """
        parameters: list of Tensor parameters
        lr: learning rate
        momentum: momentum coefficient (default 0.9)
        """
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum

        # Initialize velocity for each parameter
        self.velocities = {
            id(p): np.zeros_like(p.data) for p in self.parameters
        }

    def step(self):
        """
        Update all parameters using SGD with Momentum
        """
        for p in self.parameters:
            if p.grad is None:
                continue

            assert p.data.shape == p.grad.shape, (
                f"Gradient shape mismatch: "
                f"{p.data.shape} vs {p.grad.shape}"
            )

            v = self.velocities[id(p)]

            # Momentum update
            v[:] = self.momentum * v - self.lr * p.grad

            # Apply update
            p.data += v

    def zero_grad(self):
        """
        Reset gradients to zero
        """
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

class RMSPropOptimizer:
    def __init__(self, parameters, lr=0.001, beta=0.9, eps=1e-8):
        """
        parameters: list of Tensor parameters
        lr: learning rate
        beta: decay rate for squared gradients
        eps: numerical stability term
        """
        self.parameters = parameters
        self.lr = lr
        self.beta = beta
        self.eps = eps

        # Running average of squared gradients
        self.sq_grads = {
            id(p): np.zeros_like(p.data) for p in self.parameters
        }

    def step(self):
        """
        Update parameters using RMSProp
        """
        for p in self.parameters:
            if p.grad is None:
                continue

            assert p.data.shape == p.grad.shape, (
                f"Gradient shape mismatch: "
                f"{p.data.shape} vs {p.grad.shape}"
            )

            s = self.sq_grads[id(p)]

            # Update running average of squared gradients
            s[:] = self.beta * s + (1.0 - self.beta) * (p.grad ** 2)

            # RMSProp update
            p.data -= self.lr * p.grad / (np.sqrt(s) + self.eps)

    def zero_grad(self):
        """
        Reset gradients to zero
        """
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)


# -------------------------------------------------
# Adam Optimizer
# -------------------------------------------------
class AdamOptimizer:
    def __init__(self, parameters, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        parameters: list of Tensor parameters
        lr: learning rate
        beta1: decay rate for first moment (mean of gradients)
        beta2: decay rate for second moment (mean of squared gradients)
        eps: numerical stability term
        """
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        # Time step
        self.t = 0

        # First and second moment estimates
        self.m = {id(p): np.zeros_like(p.data) for p in self.parameters}
        self.v = {id(p): np.zeros_like(p.data) for p in self.parameters}

    def step(self):
        """
        Update parameters using Adam
        """
        self.t += 1

        for p in self.parameters:
            if p.grad is None:
                continue

            assert p.data.shape == p.grad.shape, (
                f"Gradient shape mismatch: "
                f"{p.data.shape} vs {p.grad.shape}"
            )

            m = self.m[id(p)]
            v = self.v[id(p)]

            # Update biased first moment estimate
            m[:] = self.beta1 * m + (1.0 - self.beta1) * p.grad

            # Update biased second moment estimate
            v[:] = self.beta2 * v + (1.0 - self.beta2) * (p.grad ** 2)

            # Bias correction
            m_hat = m / (1.0 - self.beta1 ** self.t)
            v_hat = v / (1.0 - self.beta2 ** self.t)

            # Adam update
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        """
        Reset gradients to zero
        """
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

# -------------------------------------------------
# AdaGrad Optimizer
# -------------------------------------------------
class AdaGradOptimizer:
    def __init__(self, parameters, lr=0.01, eps=1e-8):
        """
        parameters: list of Tensor parameters
        lr: learning rate
        eps: numerical stability term
        """
        self.parameters = parameters
        self.lr = lr
        self.eps = eps

        # Accumulated squared gradients
        self.accum_grads = {
            id(p): np.zeros_like(p.data) for p in self.parameters
        }

    def step(self):
        """
        Update parameters using AdaGrad
        """
        for p in self.parameters:
            if p.grad is None:
                continue

            assert p.data.shape == p.grad.shape, (
                f"Gradient shape mismatch: "
                f"{p.data.shape} vs {p.grad.shape}"
            )

            g2 = self.accum_grads[id(p)]

            # Accumulate squared gradients
            g2[:] += p.grad ** 2

            # AdaGrad update
            p.data -= self.lr * p.grad / (np.sqrt(g2) + self.eps)

    def zero_grad(self):
        """
        Reset gradients to zero
        """
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)


# -------------------------------------------------
# Learning Rate Schedulers
# -------------------------------------------------
class LRScheduler:
    """
    Base class for learning rate schedulers.

    A scheduler wraps an optimizer and updates its `lr` attribute. Call
    `scheduler.step()` once per epoch (after the optimizer has updated the
    parameters) to advance the schedule.
    """

    def __init__(self, optimizer, last_epoch=-1):
        """
        optimizer: optimizer instance whose `lr` will be scheduled
        last_epoch: index of the last epoch, used when resuming training
        """
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.last_epoch = last_epoch

        # Move to epoch 0 and apply the initial learning rate.
        self.step()

    def get_lr(self):
        """Return the learning rate for the current epoch."""
        raise NotImplementedError

    def step(self):
        """Advance one epoch and update the optimizer learning rate."""
        self.last_epoch += 1
        self.optimizer.lr = self.get_lr()


class StepLR(LRScheduler):
    """
    Decay the learning rate by `gamma` every `step_size` epochs.
    """

    def __init__(self, optimizer, step_size, gamma=0.1, last_epoch=-1):
        if step_size <= 0:
            raise ValueError(f"step_size must be positive, got {step_size}")
        self.step_size = step_size
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.base_lr * (self.gamma ** (self.last_epoch // self.step_size))


class ExponentialLR(LRScheduler):
    """
    Decay the learning rate by `gamma` every epoch.
    """

    def __init__(self, optimizer, gamma, last_epoch=-1):
        self.gamma = gamma
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return self.base_lr * (self.gamma ** self.last_epoch)


class CosineAnnealingLR(LRScheduler):
    """
    Cosine annealing schedule from `base_lr` to `eta_min` over `T_max` epochs.
    """

    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1):
        if T_max <= 0:
            raise ValueError(f"T_max must be positive, got {T_max}")
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch >= self.T_max:
            return self.eta_min
        cos_factor = (1.0 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2.0
        return self.eta_min + (self.base_lr - self.eta_min) * cos_factor


class ReduceLROnPlateau:
    """
    Reduce the learning rate when a monitored metric stops improving.

    Call `step(metric)` once per epoch with the value to monitor. When the
    metric has not improved for `patience` epochs, the learning rate is
    multiplied by `factor`, down to a minimum of `min_lr`.
    """

    def __init__(
        self,
        optimizer,
        mode="min",
        factor=0.1,
        patience=10,
        min_delta=0.0,
        min_lr=0.0,
    ):
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode}")
        if not 0.0 < factor <= 1.0:
            raise ValueError(f"factor must be in (0, 1], got {factor}")
        if patience < 0:
            raise ValueError(f"patience must be non-negative, got {patience}")

        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.min_delta = min_delta
        self.min_lr = min_lr

        self.best = math.inf if mode == "min" else -math.inf
        self.num_bad_epochs = 0

    def _is_improvement(self, metric):
        if self.mode == "min":
            return metric < self.best - self.min_delta
        return metric > self.best + self.min_delta

    def step(self, metric):
        """Update the schedule using the current value of `metric`."""
        if self._is_improvement(metric):
            self.best = metric
            self.num_bad_epochs = 0
            return

        self.num_bad_epochs += 1
        if self.num_bad_epochs >= self.patience:
            new_lr = max(self.optimizer.lr * self.factor, self.min_lr)
            self.optimizer.lr = new_lr
            self.num_bad_epochs = 0
