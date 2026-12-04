import numpy as np


_GRAD_ENABLED = True


class no_grad:
    """Context manager that disables graph construction."""

    def __enter__(self):
        global _GRAD_ENABLED
        self._previous = _GRAD_ENABLED
        _GRAD_ENABLED = False
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._previous
        return False


def is_grad_enabled():
    return _GRAD_ENABLED


def _as_tensor(value):
    if isinstance(value, Tensor):
        return value
    if isinstance(value, (int, float, np.number, np.ndarray, list, tuple)):
        return Tensor(np.asarray(value, dtype=np.float64), requires_grad=False)
    raise TypeError(f"Cannot interpret {type(value).__name__} as a Tensor")


def _tracking(*tensors):
    if not _GRAD_ENABLED:
        return False
    return any(isinstance(t, Tensor) and t.requires_grad for t in tensors)


def _unbroadcast(grad, shape):
    grad = np.asarray(grad)
    if grad.shape == shape:
        return grad
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


def _normalize_axis(axis, ndim):
    if axis is None:
        return None
    if isinstance(axis, (int, np.integer)):
        return (int(axis) % ndim,)
    return tuple(int(a) % ndim for a in axis)


def _expand_grad(grad, axes, keepdims, target_shape):
    grad = np.asarray(grad)
    if axes is None:
        return np.broadcast_to(grad, target_shape)
    if not keepdims:
        for axis in sorted(axes):
            grad = np.expand_dims(grad, axis=axis)
    return np.broadcast_to(grad, target_shape)


class Tensor:
    def __init__(self, data, requires_grad=True):
        if isinstance(data, Tensor):
            requires_grad = requires_grad and data.requires_grad
            data = data.data
        self.data = np.asarray(data)
        self.grad = None
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self):
        """Reverse the order of all axes (numpy's ``.T`` semantics)."""
        return self.transpose()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if not _tracking(self):
            return Tensor(self.data[idx], requires_grad=False)
        return GetItemTensor(self, idx)

    def __setitem__(self, idx, value):
        if isinstance(value, Tensor):
            self.data[idx] = value.data
        else:
            self.data[idx] = value

    def __add__(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(self.data + other.data, requires_grad=False)
        return AddTensor(self, other)

    def __radd__(self, other):
        return _as_tensor(other).__add__(self)

    def __sub__(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(self.data - other.data, requires_grad=False)
        return SubtractTensor(self, other)

    def __rsub__(self, other):
        return _as_tensor(other).__sub__(self)

    def __mul__(self, other):
        if isinstance(other, (int, float, np.number)):
            if not _tracking(self):
                return Tensor(self.data * other, requires_grad=False)
            return ScaleTensor(self, other)
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(self.data * other.data, requires_grad=False)
        return MulTensor(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __floordiv__(self, other):
        raise NotImplementedError()

    def __truediv__(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(self.data / other.data, requires_grad=False)
        return DivTensor(self, other)

    def __rtruediv__(self, other):
        return _as_tensor(other).__truediv__(self)

    def __mod__(self, other):
        raise NotImplementedError()

    def __divmod__(self, other):
        raise NotImplementedError()

    def __pow__(self, power):
        if not _tracking(self):
            return Tensor(np.power(self.data, power), requires_grad=False)
        return PowTensor(self, power)

    def __neg__(self):
        if not _tracking(self):
            return Tensor(-self.data, requires_grad=False)
        return NegTensor(self)

    def __pos__(self):
        if not _tracking(self):
            return Tensor(self.data, requires_grad=False)
        return PosTensor(self)

    def __matmul__(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(self.data @ other.data, requires_grad=False)
        return MatMulTensor(self, other)

    def __str__(self):
        return str(self.data)

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def detach(self):
        return Tensor(self.data, requires_grad=False)

    def mean(self, axis=None, keepdims=False):
        if not _tracking(self):
            return Tensor(np.mean(self.data, axis=axis, keepdims=keepdims), requires_grad=False)
        return MeanTensor(self, axis=axis, keepdims=keepdims)

    def sum(self, axis=None, keepdims=False):
        if not _tracking(self):
            return Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), requires_grad=False)
        return SumTensor(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        if not _tracking(self):
            return Tensor(np.max(self.data, axis=axis, keepdims=keepdims), requires_grad=False)
        return MaxTensor(self, axis=axis, keepdims=keepdims)

    def min(self, axis=None, keepdims=False):
        if not _tracking(self):
            return Tensor(np.min(self.data, axis=axis, keepdims=keepdims), requires_grad=False)
        return MinTensor(self, axis=axis, keepdims=keepdims)

    def argmax(self, axis=None):
        return Tensor(np.argmax(self.data, axis=axis), requires_grad=False)

    def maximum(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(np.maximum(self.data, other.data), requires_grad=False)
        return MaximumTensor(self, other)

    def minimum(self, other):
        other = _as_tensor(other)
        if not _tracking(self, other):
            return Tensor(np.minimum(self.data, other.data), requires_grad=False)
        return MinimumTensor(self, other)

    def where(self, condition, other):
        other = _as_tensor(other)
        cond = condition.data if isinstance(condition, Tensor) else np.asarray(condition)
        if not _tracking(self, other):
            return Tensor(np.where(cond, self.data, other.data), requires_grad=False)
        return WhereTensor(self, cond, other)

    def log_softmax(self, axis=-1):
        if not _tracking(self):
            shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
            log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
            return Tensor(shifted - log_sum_exp, requires_grad=False)
        return LogSoftmaxTensor(self, axis=axis)

    def softmax(self, axis=-1):
        """Numerically stable softmax implemented as ``log_softmax`` + ``exp``."""
        return self.log_softmax(axis=axis).exp()

    def relu(self):
        if not _tracking(self):
            return Tensor(np.maximum(self.data, 0), requires_grad=False)
        return ReluTensor(self)

    def tanh(self):
        if not _tracking(self):
            return Tensor(np.tanh(self.data), requires_grad=False)
        return TanhTensor(self)

    def sigmoid(self):
        if not _tracking(self):
            return Tensor(1 / (1 + np.exp(-self.data)), requires_grad=False)
        return SigmoidTensor(self)

    def abs(self):
        if not _tracking(self):
            return Tensor(np.abs(self.data), requires_grad=False)
        return AbsTensor(self)

    def exp(self):
        if not _tracking(self):
            return Tensor(np.exp(self.data), requires_grad=False)
        return ExpTensor(self)

    def log(self):
        if not _tracking(self):
            return Tensor(np.log(self.data), requires_grad=False)
        return LogTensor(self)

    def sqrt(self):
        if not _tracking(self):
            return Tensor(np.sqrt(self.data), requires_grad=False)
        return SqrtTensor(self)

    def clip(self, min=None, max=None):
        if not _tracking(self):
            return Tensor(np.clip(self.data, min, max), requires_grad=False)
        return ClipTensor(self, min=min, max=max)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if not _tracking(self):
            return Tensor(self.data.reshape(shape), requires_grad=False)
        return ReshapeTensor(self, shape)

    def transpose(self, *axes):
        """
        Permute axes, numpy-style.

        ``x.transpose()`` reverses all axes, ``x.transpose(0, 2, 1, 3)`` uses
        the given order. A single tuple/list is also accepted.
        """
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if not axes:
            axes = tuple(reversed(range(self.data.ndim)))
        axes = tuple(int(axis) % self.data.ndim for axis in axes)
        if len(axes) != self.data.ndim or sorted(axes) != list(range(self.data.ndim)):
            raise ValueError(
                f"transpose axes {axes} must be a permutation of {tuple(range(self.data.ndim))}"
            )
        if not _tracking(self):
            return Tensor(np.transpose(self.data, axes), requires_grad=False)
        return TransposeTensor(self, axes)

    def _parents(self):
        """Direct graph dependencies (inputs) of this node, if any."""
        return [v for v in self.__dict__.values() if isinstance(v, Tensor)]

    def _is_leaf(self):
        return not self._parents()

    def _local_backward(self):
        """Push self.grad (already fully accumulated) into direct parents."""
        pass

    def backward(self, grad=None, retain_graph=False, create_graph=False):
        if create_graph:
            raise NotImplementedError(
                "create_graph (higher-order gradients) is not supported"
            )
        if not self.requires_grad:
            raise RuntimeError(
                "cannot call backward on a tensor that does not require grad"
            )
        if getattr(self, "_graph_freed", False) and not retain_graph:
            raise RuntimeError(
                "Trying to backward through the graph a second time, but the "
                "graph has already been freed. Specify retain_graph=True to "
                "backward again."
            )

        if grad is None:
            grad = np.ones_like(self.data)
        if isinstance(grad, Tensor):
            grad = grad.data
        grad = np.asarray(grad)

        topo = []
        visited = {id(self)}
        stack = [(self, iter(self._parents()))]
        while stack:
            node, children = stack[-1]
            for parent in children:
                if id(parent) not in visited:
                    visited.add(id(parent))
                    stack.append((parent, iter(parent._parents())))
                    break
            else:
                topo.append(node)
                stack.pop()

        for node in topo:
            if node is self:
                continue
            if node._is_leaf():
                if node.grad is None or not node.requires_grad:
                    node.grad = np.zeros_like(node.data)
            else:
                node.grad = np.zeros_like(node.data)
        self.grad = grad

        for node in reversed(topo):
            node._local_backward()

        if not retain_graph:
            for node in topo:
                if not node._is_leaf():
                    node._graph_freed = True


class GetItemTensor(Tensor):
    def __init__(self, x, idx):
        super().__init__(np.asarray(x.data[idx]))
        self._x = x
        self._idx = idx

    def _local_backward(self):
        x_grad = np.zeros_like(self._x.data)
        np.add.at(x_grad, self._idx, self.grad)
        self._x.grad = self._x.grad + x_grad


class AbsTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.abs(x.data))
        self._x = x

    def _local_backward(self):
        x_grad = self.grad * np.sign(self._x.data)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class MulTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data * y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad
        x_grad = _unbroadcast(grad * self._y.data, self._x.data.shape)
        y_grad = _unbroadcast(grad * self._x.data, self._y.data.shape)
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class DivTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data / y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad
        x_grad = _unbroadcast(grad / self._y.data, self._x.data.shape)
        y_grad = _unbroadcast(
            -grad * self._x.data / (self._y.data ** 2), self._y.data.shape
        )
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class ExpTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.exp(x.data))
        self._x = x

    def _local_backward(self):
        self._x.grad = self._x.grad + self.grad * self.data


class LogTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.log(x.data))
        self._x = x

    def _local_backward(self):
        x_grad = self.grad / self._x.data
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class SqrtTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.sqrt(x.data))
        self._x = x

    def _local_backward(self):
        x_grad = self.grad * 0.5 / self.data
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class ClipTensor(Tensor):
    def __init__(self, x, min=None, max=None):
        super().__init__(np.clip(x.data, min, max))
        self._x = x
        self._min = min
        self._max = max

    def _local_backward(self):
        mask = np.ones_like(self._x.data, dtype=bool)
        if self._min is not None:
            mask &= self._x.data >= self._min
        if self._max is not None:
            mask &= self._x.data <= self._max
        x_grad = self.grad * mask
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class ReluTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.maximum(x.data, 0))
        self._x = x

    def _local_backward(self):
        x_grad = self.grad * (self._x.data > 0).astype(float)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class TanhTensor(Tensor):
    def __init__(self, x):
        data = np.tanh(x.data)
        super().__init__(data)
        self._x = x

    def _local_backward(self):
        x_grad = self.grad * (1 - self.data ** 2)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class SigmoidTensor(Tensor):
    def __init__(self, x):
        data = 1 / (1 + np.exp(-x.data))
        super().__init__(data)
        self._x = x

    def _local_backward(self):
        x_grad = self.grad * self.data * (1 - self.data)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class MatMulTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data @ y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad
        # Support both 2-D and batched matmul (``np.matmul`` semantics).
        x_grad = _unbroadcast(
            grad @ np.swapaxes(self._y.data, -1, -2), self._x.data.shape
        )
        y_grad = _unbroadcast(
            np.swapaxes(self._x.data, -1, -2) @ grad, self._y.data.shape
        )
        assert (
            x_grad.shape == self._x.data.shape
        ), f"x_grad shape mismatch: {x_grad.shape} != {self._x.data.shape}"
        assert (
            y_grad.shape == self._y.data.shape
        ), f"y_grad shape mismatch: {y_grad.shape} != {self._y.data.shape}"
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class PosTensor(Tensor):
    def __init__(self, x):
        super().__init__(x.data)
        self._x = x

    def _local_backward(self):
        x_grad = self.grad
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class NegTensor(Tensor):
    def __init__(self, x):
        super().__init__(-x.data)
        self._x = x

    def _local_backward(self):
        x_grad = -self.grad
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class PowTensor(Tensor):
    def __init__(self, x, power):
        super().__init__(np.power(x.data, power))
        self._x = x
        self.power = power

    def _local_backward(self):
        grad = self.grad
        assert grad.shape == self.data.shape
        x_grad = self._x.data ** (self.power - 1.0)
        x_grad *= self.power
        x_grad *= grad
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class AddTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data + y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad
        x_grad = _unbroadcast(grad, self._x.data.shape)
        y_grad = _unbroadcast(grad, self._y.data.shape)
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class SubtractTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data - y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad
        x_grad = _unbroadcast(grad, self._x.data.shape)
        y_grad = _unbroadcast(-grad, self._y.data.shape)
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class ScaleTensor(Tensor):
    def __init__(self, x, scale: float):
        super().__init__(x.data * scale)
        self._x = x
        self._scale = scale

    def _local_backward(self):
        grad = self.grad
        assert grad.shape == self.data.shape
        output_grad = grad * self._scale
        assert output_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + output_grad


class MeanTensor(Tensor):
    def __init__(self, x, axis=None, keepdims=False):
        super().__init__(np.mean(x.data, axis=axis, keepdims=keepdims))
        self._x = x
        self._axis = axis
        self._keepdims = keepdims
        self._axes = _normalize_axis(axis, x.data.ndim)
        if self._axes is None:
            self._count = x.data.size
        else:
            self._count = int(np.prod([x.data.shape[a] for a in self._axes]))

    def _local_backward(self):
        grad = self.grad / self._count
        if self._axes is None:
            x_grad = np.broadcast_to(grad, self._x.data.shape)
        else:
            x_grad = _expand_grad(
                grad, self._axes, self._keepdims, self._x.data.shape
            )
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class SumTensor(Tensor):
    def __init__(self, x, axis=None, keepdims=False):
        super().__init__(np.sum(x.data, axis=axis, keepdims=keepdims))
        self._x = x
        self._axis = axis
        self._keepdims = keepdims
        self._axes = _normalize_axis(axis, x.data.ndim)

    def _local_backward(self):
        if self._axes is None:
            x_grad = np.broadcast_to(self.grad, self._x.data.shape)
        else:
            x_grad = _expand_grad(
                self.grad, self._axes, self._keepdims, self._x.data.shape
            )
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class MaxTensor(Tensor):
    def __init__(self, x, axis=None, keepdims=False):
        super().__init__(np.max(x.data, axis=axis, keepdims=keepdims))
        self._x = x
        self._axis = axis
        self._keepdims = keepdims
        self._axes = _normalize_axis(axis, x.data.ndim)

    def _local_backward(self):
        x_data = self._x.data
        if self._axes is None:
            mask = x_data == np.max(x_data)
            count = mask.sum()
            grad = np.broadcast_to(self.grad, x_data.shape)
        else:
            max_values = np.max(x_data, axis=self._axes, keepdims=True)
            mask = x_data == max_values
            count = mask.sum(axis=self._axes, keepdims=True)
            grad = _expand_grad(
                self.grad, self._axes, self._keepdims, x_data.shape
            )
        x_grad = np.where(mask, grad / count, 0.0)
        assert x_grad.shape == x_data.shape
        self._x.grad = self._x.grad + x_grad


class MinTensor(Tensor):
    def __init__(self, x, axis=None, keepdims=False):
        super().__init__(np.min(x.data, axis=axis, keepdims=keepdims))
        self._x = x
        self._axis = axis
        self._keepdims = keepdims
        self._axes = _normalize_axis(axis, x.data.ndim)

    def _local_backward(self):
        x_data = self._x.data
        if self._axes is None:
            mask = x_data == np.min(x_data)
            count = mask.sum()
            grad = np.broadcast_to(self.grad, x_data.shape)
        else:
            min_values = np.min(x_data, axis=self._axes, keepdims=True)
            mask = x_data == min_values
            count = mask.sum(axis=self._axes, keepdims=True)
            grad = _expand_grad(
                self.grad, self._axes, self._keepdims, x_data.shape
            )
        x_grad = np.where(mask, grad / count, 0.0)
        assert x_grad.shape == x_data.shape
        self._x.grad = self._x.grad + x_grad


class MaximumTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(np.maximum(x.data, y.data))
        self._x = x
        self._y = y

    def _local_backward(self):
        x_data = self._x.data
        y_data = self._y.data
        ties = x_data == y_data
        x_local = (x_data > y_data).astype(float) + 0.5 * ties
        y_local = (y_data > x_data).astype(float) + 0.5 * ties
        x_grad = _unbroadcast(self.grad * x_local, x_data.shape)
        y_grad = _unbroadcast(self.grad * y_local, y_data.shape)
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class MinimumTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(np.minimum(x.data, y.data))
        self._x = x
        self._y = y

    def _local_backward(self):
        x_data = self._x.data
        y_data = self._y.data
        ties = x_data == y_data
        x_local = (x_data < y_data).astype(float) + 0.5 * ties
        y_local = (y_data < x_data).astype(float) + 0.5 * ties
        x_grad = _unbroadcast(self.grad * x_local, x_data.shape)
        y_grad = _unbroadcast(self.grad * y_local, y_data.shape)
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class WhereTensor(Tensor):
    def __init__(self, x, condition, y):
        cond = np.asarray(condition, dtype=bool)
        super().__init__(np.where(cond, x.data, y.data))
        self._x = x
        self._y = y
        self._condition = cond

    def _local_backward(self):
        x_grad = _unbroadcast(
            np.where(self._condition, self.grad, 0.0), self._x.data.shape
        )
        y_grad = _unbroadcast(
            np.where(self._condition, 0.0, self.grad), self._y.data.shape
        )
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class LogSoftmaxTensor(Tensor):
    """
    Numerically stable log-softmax: shifts by the row max before
    exponentiating so exp() never sees large positive logits.
    """

    def __init__(self, x, axis=-1):
        shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        data = shifted - log_sum_exp
        super().__init__(data)
        self._x = x
        self._axis = axis

    def _local_backward(self):
        grad = self.grad
        softmax = np.exp(self.data)
        grad_sum = np.sum(grad, axis=self._axis, keepdims=True)
        x_grad = grad - softmax * grad_sum
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class HuberTensor(Tensor):
    """
    Elementwise Huber (smooth L1): quadratic for |x| <= delta,
    linear beyond -- keeps large-residual gradients bounded like MAE
    while staying differentiable (unlike MAE) near zero.
    """

    def __init__(self, x, delta=1.0):
        abs_x = np.abs(x.data)
        quadratic = 0.5 * x.data ** 2
        linear = delta * (abs_x - 0.5 * delta)
        data = np.where(abs_x <= delta, quadratic, linear)
        super().__init__(data)
        self._x = x
        self._delta = delta

    def _local_backward(self):
        grad = self.grad
        x_data = self._x.data
        delta = self._delta
        local_grad = np.where(np.abs(x_data) <= delta, x_data, delta * np.sign(x_data))
        x_grad = grad * local_grad
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class ReshapeTensor(Tensor):
    def __init__(self, x, shape):
        super().__init__(x.data.reshape(shape))
        self._x = x
        self._orig_shape = x.data.shape

    def _local_backward(self):
        x_grad = self.grad.reshape(self._orig_shape)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class TransposeTensor(Tensor):
    def __init__(self, x, axes):
        super().__init__(np.transpose(x.data, axes))
        self._x = x
        self._axes = axes
        self._inverse_axes = tuple(np.argsort(axes))

    def _local_backward(self):
        x_grad = np.transpose(self.grad, self._inverse_axes)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class Conv2DTensor(Tensor):
    """
    2D cross-correlation (PyTorch/TF conv2d convention, no kernel flip).
    x:      (B, C_in, H, W)
    weight: (C_out, C_in, kh, kw)
    bias:   (C_out,)
    """

    def __init__(self, x, weight, bias, stride=1):
        B, C_in, H, W = x.data.shape
        C_out, _, kh, kw = weight.data.shape
        s = stride

        H_out = (H - kh) // s + 1
        W_out = (W - kw) // s + 1

        out = np.zeros((B, C_out, H_out, W_out))
        x_np, w_np, b_np = x.data, weight.data, bias.data

        for b in range(B):
            for oc in range(C_out):
                for i in range(H_out):
                    for j in range(W_out):
                        hs, ws = i * s, j * s
                        region = x_np[b, :, hs:hs + kh, ws:ws + kw]
                        out[b, oc, i, j] = np.sum(region * w_np[oc]) + b_np[oc]

        super().__init__(out)
        self._x = x
        self._weight = weight
        self._bias = bias
        self._stride = s
        self._kernel_size = (kh, kw)

    def _local_backward(self):
        grad = self.grad
        x_np = self._x.data
        w_np = self._weight.data
        s = self._stride
        kh, kw = self._kernel_size
        B, C_out, H_out, W_out = grad.shape

        dx = np.zeros_like(x_np)
        dw = np.zeros_like(w_np)
        db = np.zeros_like(self._bias.data)

        for b in range(B):
            for oc in range(C_out):
                for i in range(H_out):
                    for j in range(W_out):
                        g = grad[b, oc, i, j]
                        hs, ws = i * s, j * s
                        dw[oc] += g * x_np[b, :, hs:hs + kh, ws:ws + kw]
                        dx[b, :, hs:hs + kh, ws:ws + kw] += g * w_np[oc]
                        db[oc] += g

        assert dx.shape == self._x.data.shape
        assert dw.shape == self._weight.data.shape
        assert db.shape == self._bias.data.shape
        self._x.grad = self._x.grad + dx
        self._weight.grad = self._weight.grad + dw
        self._bias.grad = self._bias.grad + db


def where(condition, x, y):
    return _as_tensor(x).where(condition, y)
