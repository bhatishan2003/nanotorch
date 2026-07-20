import numpy as np

class Tensor:
    def __init__(self, data):
        self.data = data
        self.grad = None

    def __getitem__(self, idx):
        return Tensor(self.data[idx])

    def __setitem__(self, idx, value):
        if isinstance(value, Tensor):
            self.data[idx] = value.data
        else:
            self.data[idx] = value


    def __add__(self, other):
        return AddTensor(self, other)

    def __sub__(self, other):
        return SubtractTensor(self, other)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return MulTensor(self, other)
        elif isinstance(other, (int, float)):
            return ScaleTensor(self, other)
        else:
            raise NotImplementedError()

    def __floordiv__(self, other):
        raise NotImplementedError()

    def __truediv__(self, other):
        raise NotImplementedError()

    def __mod__(self, other):
        raise NotImplementedError()

    def __divmod__(self, other):
        raise NotImplementedError()

    def __pow__(self, power):
        return PowTensor(self, power)

    def __neg__(self):
        return NegTensor(self)

    def __pos__(self):
        return PosTensor(self)

    def __matmul__(self, other):
        return MatMulTensor(self, other)

    def __str__(self):
        return str(self.data)

    def shape(self):
        return self.data.shape

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)

    def mean(self, axis=None):
        return MeanTensor(self, axis=axis)

    def sum(self, axis=None):
        return SumTensor(self, axis=axis)

    def log_softmax(self, axis=-1):
        return LogSoftmaxTensor(self, axis=axis)

    def relu(self):
        return ReluTensor(self)

    def tanh(self):
        return TanhTensor(self)

    def sigmoid(self):
        return SigmoidTensor(self)

    def abs(self):
        return AbsTensor(self)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return ReshapeTensor(self, shape)

    def _parents(self):
        """Direct graph dependencies (inputs) of this node, if any.
        Generic over however many Tensor-valued attributes a node holds
        (binary ops have two, e.g. Conv2DTensor has three: input/weight/bias)."""
        return [v for v in self.__dict__.values() if isinstance(v, Tensor)]

    def _local_backward(self):
        """Push self.grad (already fully accumulated) into direct parents.
        Leaf tensors have no parents, so this is a no-op by default."""
        pass

    def backward(self, grad=None):
        """
        Reverse-mode autograd entry point.

        Builds a single topological order of the graph reachable from this
        node (each node visited exactly once, however many times it is
        reused downstream), then walks it in reverse, accumulating
        gradients into each node before it propagates them further.

        This avoids re-walking shared subgraphs once per consumer, which is
        what made backward() on architectures with heavy value reuse
        (e.g. LSTM's hidden/cell state feeding four gates per timestep)
        blow up combinatorially with sequence length.
        """
        if grad is None:
            grad = np.ones_like(self.data)
        grad = np.asarray(grad)

        # Iterative post-order DFS: dependencies land in `topo` before the
        # nodes that depend on them. Iterative (not recursive) so graph
        # depth (e.g. long sequences) can't blow the Python call stack.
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
            node.grad = np.zeros_like(node.data)
        self.grad = grad

        for node in reversed(topo):
            node._local_backward()


class AbsTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.abs(x.data))
        self._x = x

    def _local_backward(self):
        grad = self.grad
        x_grad = grad * np.sign(self._x.data)
        assert x_grad.shape == self._x.shape()
        self._x.grad = self._x.grad + x_grad

class MulTensor(Tensor):
    def __init__(self, x, y):
        assert x.shape() == y.shape()
        super().__init__(x.data * y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad

        x_grad = grad * self._y.data
        y_grad = grad * self._x.data

        assert x_grad.shape == self._x.shape()
        assert y_grad.shape == self._y.shape()
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class ReluTensor(Tensor):
    def __init__(self, x):
        super().__init__(np.maximum(x.data, 0))
        self._x = x

    def _local_backward(self):
        grad = self.grad

        x_grad = grad * (self._x.data > 0).astype(float)
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad

class TanhTensor(Tensor):
    def __init__(self, x):
        data = np.tanh(x.data)
        super().__init__(data)
        self._x = x

    def _local_backward(self):
        grad = self.grad

        x_grad = grad * (1 - self.data ** 2)
        assert x_grad.shape == self._x.data.shape

        self._x.grad = self._x.grad + x_grad

class SigmoidTensor(Tensor):
    def __init__(self, x):
        data = 1 / (1 + np.exp(-x.data))
        super().__init__(data)
        self._x = x

    def _local_backward(self):
        grad = self.grad

        x_grad = grad * self.data * (1 - self.data)
        assert x_grad.shape == self._x.data.shape

        self._x.grad = self._x.grad + x_grad

class MatMulTensor(Tensor):
    def __init__(self, x, y):
        super().__init__(x.data @ y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad

        x_grad = grad @ self._y.data.T
        y_grad = self._x.data.T @ grad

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
        grad = self.grad

        x_grad = grad
        assert x_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + x_grad


class NegTensor(Tensor):
    def __init__(self, x):
        super().__init__(-x.data)
        self._x = x

    def _local_backward(self):
        grad = self.grad

        x_grad = -grad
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
       # assert x.shape() == y.shape()
        super().__init__(x.data + y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad

        x_grad = grad
        y_grad = grad
        assert x_grad.shape == self._x.data.shape
        assert y_grad.shape == self._y.data.shape
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad + y_grad


class SubtractTensor(Tensor):
    def __init__(self, x, y):
        assert x.shape() == y.shape()
        super().__init__(x.data - y.data)
        self._x = x
        self._y = y

    def _local_backward(self):
        grad = self.grad

        x_grad = grad
        y_grad = grad
        assert x_grad.shape == self._x.data.shape
        assert y_grad.shape == self._y.data.shape
        self._x.grad = self._x.grad + x_grad
        self._y.grad = self._y.grad - y_grad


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
    def __init__(self, x, axis=None):
        # Initialize the base class with the mean along the specified axis
        super().__init__(np.mean(x.data, axis=axis))
        self._x = x
        self._axis = axis
        if self._axis is None:
            self._axis_size = np.prod(self._x.data.shape)
        else:
            self._axis_size = self._x.data.shape[self._axis]

    def _local_backward(self):
        grad = self.grad
        assert grad.shape == self.data.shape
        output_grad = np.broadcast_to(grad / self._axis_size, self._x.data.shape)
        assert output_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + output_grad


class SumTensor(Tensor):
    def __init__(self, x, axis=None):
        super().__init__(np.sum(x.data, axis=axis))
        self._x = x
        self._axis = axis

    def _local_backward(self):
        grad = self.grad
        if self._axis is None:
            output_grad = np.ones_like(self._x.data) * grad
        else:
            output_grad = np.broadcast_to(
                np.expand_dims(grad, axis=self._axis), self._x.data.shape
            )
        assert output_grad.shape == self._x.data.shape
        self._x.grad = self._x.grad + output_grad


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
