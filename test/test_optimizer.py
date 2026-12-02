import numpy as np
import pytest

from nanotorch.optimizer import (
    AdaGradOptimizer,
    AdamOptimizer,
    CosineAnnealingLR,
    ExponentialLR,
    ReduceLROnPlateau,
    RMSPropOptimizer,
    SGDMomentumOptimizer,
    SGDOptimizer,
    StepLR,
    clip_grad_norm_,
    clip_grad_value_,
)
from nanotorch.tensor import Tensor


# ------------------------------
# Fixtures
# ------------------------------
@pytest.fixture
def tensor_param():
    t = Tensor(np.array([1.0, 2.0, 3.0]))
    t.grad = np.array([0.1, 0.1, 0.1])
    return t

@pytest.fixture
def tensor_param_no_grad():
    t = Tensor(np.array([1.0, 2.0, 3.0]))
    t.grad = None
    return t

# ------------------------------
# Helper to test basic optimizer behavior
# ------------------------------
def basic_step_zero_test(OptimizerClass, tensor_param):
    orig_data = tensor_param.data.copy()
    opt = OptimizerClass([tensor_param], lr=0.1)

    # Step should update parameter
    opt.step()
    assert not np.allclose(tensor_param.data, orig_data), "Step did not update parameter"

    # Zero gradients should reset grad
    opt.zero_grad()
    assert np.all(tensor_param.grad == 0), "Zero grad did not reset gradients"

# ------------------------------
# Tests for SGDOptimizer
# ------------------------------
def test_sgd_step_zero(tensor_param):
    basic_step_zero_test(SGDOptimizer, tensor_param)

def test_sgd_no_grad(tensor_param_no_grad):
    opt = SGDOptimizer([tensor_param_no_grad])
    # Should not raise error
    opt.step()
    opt.zero_grad()
    assert tensor_param_no_grad.grad is None or np.all(tensor_param_no_grad.grad == 0)

# ------------------------------
# Tests for SGDMomentumOptimizer
# ------------------------------
def test_sgd_momentum_step_zero(tensor_param):
    basic_step_zero_test(SGDMomentumOptimizer, tensor_param)

# ------------------------------
# Tests for RMSPropOptimizer
# ------------------------------
def test_rmsprop_step_zero(tensor_param):
    basic_step_zero_test(RMSPropOptimizer, tensor_param)

# ------------------------------
# Tests for AdamOptimizer
# ------------------------------
def test_adam_step_zero(tensor_param):
    basic_step_zero_test(AdamOptimizer, tensor_param)

# ------------------------------
# Tests for AdaGradOptimizer
# ------------------------------
def test_adagrad_step_zero(tensor_param):
    basic_step_zero_test(AdaGradOptimizer, tensor_param)

# ------------------------------
# Test gradient shape mismatch
# ------------------------------
def test_shape_mismatch():
    t = Tensor(np.array([1.0, 2.0]))
    t.grad = np.array([0.1, 0.1, 0.1])  # wrong shape

    for OptimizerClass in [SGDOptimizer, SGDMomentumOptimizer, RMSPropOptimizer, AdamOptimizer, AdaGradOptimizer]:
        opt = OptimizerClass([t])
        with pytest.raises(AssertionError):
            opt.step()

# ------------------------------
# Tests for gradient clipping
# ------------------------------
def test_clip_grad_norm_clips_above_max_norm():
    t = Tensor(np.array([3.0, 4.0]))
    t.grad = np.array([3.0, 4.0])

    total_norm = clip_grad_norm_([t], max_norm=1.0)

    assert np.isclose(total_norm, 5.0)
    assert np.isclose(np.linalg.norm(t.grad), 1.0, atol=1e-5)
    assert np.allclose(t.grad, [0.6, 0.8], atol=1e-5)


def test_clip_grad_norm_leaves_small_grads_unchanged():
    t = Tensor(np.array([1.0, 2.0]))
    t.grad = np.array([0.3, 0.4])

    total_norm = clip_grad_norm_([t], max_norm=1.0)

    assert np.isclose(total_norm, 0.5)
    assert np.allclose(t.grad, [0.3, 0.4])


def test_clip_grad_norm_inf_norm():
    t = Tensor(np.array([3.0, -4.0]))
    t.grad = np.array([3.0, -4.0])

    total_norm = clip_grad_norm_(t, max_norm=2.0, norm_type=float("inf"))

    assert np.isclose(total_norm, 4.0)
    assert np.allclose(t.grad, [1.5, -2.0])


def test_clip_grad_norm_handles_no_gradients():
    t = Tensor(np.array([1.0, 2.0]))
    t.grad = None

    assert clip_grad_norm_([t], max_norm=1.0) == 0.0


def test_clip_grad_value_clamps_each_element():
    t = Tensor(np.array([1.0, 2.0, 3.0]))
    t.grad = np.array([-2.0, 0.5, 3.0])

    clip_grad_value_([t], clip_value=1.0)

    assert np.allclose(t.grad, [-1.0, 0.5, 1.0])


# ------------------------------
# Tests for learning rate schedulers
# ------------------------------
def test_step_lr():
    t = Tensor(np.array([1.0]))
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = StepLR(opt, step_size=2, gamma=0.5)

    assert np.isclose(opt.lr, 1.0)
    scheduler.step()
    assert np.isclose(opt.lr, 1.0)
    scheduler.step()
    assert np.isclose(opt.lr, 0.5)
    scheduler.step()
    assert np.isclose(opt.lr, 0.5)
    scheduler.step()
    assert np.isclose(opt.lr, 0.25)


def test_exponential_lr():
    t = Tensor(np.array([1.0]))
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = ExponentialLR(opt, gamma=0.5)

    assert np.isclose(opt.lr, 1.0)
    scheduler.step()
    assert np.isclose(opt.lr, 0.5)
    scheduler.step()
    assert np.isclose(opt.lr, 0.25)


def test_cosine_annealing_lr():
    t = Tensor(np.array([1.0]))
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = CosineAnnealingLR(opt, T_max=4, eta_min=0.0)

    assert np.isclose(opt.lr, 1.0)
    scheduler.step()
    assert np.isclose(opt.lr, 0.5 * (1.0 + np.cos(np.pi / 4)))
    scheduler.step()
    scheduler.step()
    scheduler.step()
    assert np.isclose(opt.lr, 0.0)
    scheduler.step()
    assert np.isclose(opt.lr, 0.0)


def test_reduce_lr_on_plateau_min_mode():
    t = Tensor(np.array([1.0]))
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    scheduler.step(1.0)  # improvement
    assert np.isclose(opt.lr, 1.0)

    scheduler.step(2.0)  # bad epoch 1
    assert np.isclose(opt.lr, 1.0)

    scheduler.step(3.0)  # bad epoch 2 -> reduce
    assert np.isclose(opt.lr, 0.5)

    scheduler.step(0.5)  # improvement
    assert np.isclose(opt.lr, 0.5)


def test_reduce_lr_on_plateau_max_mode():
    t = Tensor(np.array([1.0]))
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)

    scheduler.step(1.0)  # improvement
    assert np.isclose(opt.lr, 1.0)

    scheduler.step(0.5)  # bad epoch -> reduce
    assert np.isclose(opt.lr, 0.5)


def test_scheduler_lr_is_used_by_optimizer():
    t = Tensor(np.array([1.0]))
    t.grad = np.array([1.0])
    opt = SGDOptimizer([t], lr=1.0)
    scheduler = ExponentialLR(opt, gamma=0.5)

    scheduler.step()  # lr becomes 0.5
    opt.step()

    assert np.isclose(t.data, 0.5)
