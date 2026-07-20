from .tensor import Tensor, Conv2DTensor, HuberTensor
import numpy as np
from abc import ABC, abstractmethod

class BaseLayer(ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self):
        """Collect direct Tensor parameters"""
        params = []
        for value in self.__dict__.values():
            if isinstance(value, Tensor):
                params.append(value)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Tensor):
                        params.append(item)
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, Tensor):
                        params.append(item)
        return params
    
    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()


class LinearLayer(BaseLayer):
    def __init__(self, input_size, output_size):
        self.input_size = input_size
        self.output_size = output_size
        # He/Kaiming init: zero-centered and scaled by fan-in, matches the
        # ReLU activations most models here stack this layer with. The
        # previous np.random.rand(...) was uniform on [0, 1) with no
        # scaling -- all-positive, unscaled weights bias every unit's
        # pre-activation toward the same sign and magnitude regardless of
        # input, which made deeper stacks (e.g. CNN's two LinearLayers)
        # collapse to predicting the same output for every input.
        self.weight = Tensor(np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size))
        self.bias = Tensor(np.zeros((1, output_size)))
    
    def forward(self, x):
        return (x @ self.weight) + (Tensor(np.ones((x.shape()[0],1))) @ self.bias)


class MSELoss:
    def __init__(self):
        pass
    
    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)
    
    def forward(self, y_true, y_pred):
        return ((y_true - y_pred)**2).mean()


class MAELoss:
    """
    Mean Absolute Error (MAE)
    Can be used as loss or metric
    """
    def __init__(self):
        pass

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        return (y_true - y_pred).abs().mean()

class L1Loss:
    def __init__(self):
        pass
    
    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)
    
    def forward(self, y_true, y_pred):
        return (y_true - y_pred).abs().mean()

class CrossEntropyLoss:
    """
    Cross-entropy loss for multi-class classification.
    y_true: one-hot encoded targets, same shape as y_pred
    y_pred: raw logits (softmax applied internally)
    """
    def __init__(self):
        pass

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        log_probs = y_pred.log_softmax(axis=-1)
        return -((y_true * log_probs).sum(axis=1).mean())


class HuberLoss:
    """
    Smooth L1 / Huber loss: quadratic near zero, linear for large
    residuals -- less sensitive to outliers than MSE while staying
    differentiable at zero (unlike MAE).
    """
    def __init__(self, delta=1.0):
        self.delta = delta

    def __call__(self, y_true, y_pred):
        return self.forward(y_true, y_pred)

    def forward(self, y_true, y_pred):
        return HuberTensor(y_true - y_pred, delta=self.delta).mean()


class EarlyStopping:
    """
    Early stopping based on training loss
    """
    def __init__(self, patience=10, min_delta=0.0):
        """
        patience: epochs to wait after last improvement
        min_delta: minimum loss decrease to be considered improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.counter = 0
        self.should_stop = False

    def step(self, current_loss):
        """
        Call once per epoch with training loss
        """
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True


class RNNLayer(BaseLayer):
    """
    Vanilla RNN (many-to-one)
    Matches: nn.RNN(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        # x_t → h_t
        self.weight_x = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        # h_{t-1} → h_t
        self.weight_h = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_x = Tensor(np.zeros((hidden_size)))
        self.bias_h = Tensor(np.zeros((hidden_size)))
    
    def forward(self, x, hidden_state):
        out_1, out_2 = x @ self.weight_x, hidden_state @ self.weight_h
        for i in range(x.shape()[0]):
            out_1[i] = out_1[i] + self.bias_x
            out_2[i] = out_2[i] + self.bias_h
        return (out_1 + out_2).tanh()


class LSTMLayer(BaseLayer):
    """
    Vanilla LSTM (many-to-one)
    Matches: nn.LSTM(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Input gate
        self.weight_xi = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hi = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_i = Tensor(np.zeros((hidden_size)))

        # Forget gate
        self.weight_xf = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hf = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_f = Tensor(np.zeros((hidden_size)))

        # Candidate cell state
        self.weight_xg = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hg = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_g = Tensor(np.zeros((hidden_size)))

        # Output gate
        self.weight_xo = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_ho = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_o = Tensor(np.zeros((hidden_size)))

    def _gate(self, x, hidden_state, weight_x, weight_h, bias):
        out_1, out_2 = x @ weight_x, hidden_state @ weight_h
        for i in range(x.shape()[0]):
            out_1[i] = out_1[i] + bias
        return out_1 + out_2

    def forward(self, x, hidden_state, cell_state):
        i_t = self._gate(x, hidden_state, self.weight_xi, self.weight_hi, self.bias_i).sigmoid()
        f_t = self._gate(x, hidden_state, self.weight_xf, self.weight_hf, self.bias_f).sigmoid()
        g_t = self._gate(x, hidden_state, self.weight_xg, self.weight_hg, self.bias_g).tanh()
        o_t = self._gate(x, hidden_state, self.weight_xo, self.weight_ho, self.bias_o).sigmoid()

        cell_state = (f_t * cell_state) + (i_t * g_t)
        hidden_state = o_t * cell_state.tanh()

        return hidden_state, cell_state


class GRULayer(BaseLayer):
    """
    Vanilla GRU (many-to-one)
    Matches: nn.GRU(batch_first=True) + last timestep
    """
    def __init__(self, input_size, hidden_size):
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Reset gate
        self.weight_xr = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hr = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_r = Tensor(np.zeros((hidden_size)))

        # Update gate
        self.weight_xz = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hz = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_z = Tensor(np.zeros((hidden_size)))

        # Candidate hidden state
        self.weight_xn = Tensor(np.random.randn(input_size, hidden_size) * 0.01)
        self.weight_hn = Tensor(np.random.randn(hidden_size, hidden_size) * 0.01)
        self.bias_n = Tensor(np.zeros((hidden_size)))

    def _gate(self, x, hidden_state, weight_x, weight_h, bias):
        out_1, out_2 = x @ weight_x, hidden_state @ weight_h
        for i in range(x.shape()[0]):
            out_1[i] = out_1[i] + bias
        return out_1 + out_2

    def forward(self, x, hidden_state):
        r_t = self._gate(x, hidden_state, self.weight_xr, self.weight_hr, self.bias_r).sigmoid()
        z_t = self._gate(x, hidden_state, self.weight_xz, self.weight_hz, self.bias_z).sigmoid()

        x_n = x @ self.weight_xn
        for i in range(x.shape()[0]):
            x_n[i] = x_n[i] + self.bias_n
        h_n = hidden_state @ self.weight_hn

        n_t = (x_n + r_t * h_n).tanh()

        # (1 - z_t) * n_t + z_t * hidden_state, rewritten without a scalar
        # constant since Tensor has no scalar add/sub -- algebraically
        # identical: n_t + z_t * (hidden_state - n_t).
        return n_t + z_t * (hidden_state - n_t)


class Conv2DLayer(BaseLayer):
    """
    2D Convolution Layer (with stride)
    Input:  (B, C_in, H, W)
    Output: (B, C_out, H_out, W_out)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        kh, kw = kernel_size

        self.weight = Tensor(
            np.random.randn(out_channels, in_channels, kh, kw) * 0.01
        )
        self.bias = Tensor(np.zeros(out_channels))

    def forward(self, x):
        return Conv2DTensor(x, self.weight, self.bias, stride=self.stride)

class BaseModel(ABC):
    def __init__(self):
        super().__init__()
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        pass
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self):
        """Collect parameters from direct child layers"""
        params = []
        for value in self.__dict__.values():
            if isinstance(value, BaseLayer):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, BaseLayer):
                        params.extend(item.parameters())
            elif isinstance(value, dict):
                for item in value.values():
                    if isinstance(item, BaseLayer):
                        params.extend(item.parameters())
        return params