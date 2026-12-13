import numpy as np


def _pair(y, x):
    y = np.asarray(y, dtype=np.complex128)
    x = np.asarray(x, dtype=np.complex128)
    if y.shape != x.shape:
        raise ValueError("y and x must have the same shape")
    if x.size == 0:
        raise ValueError("inputs cannot be empty")
    return y, x


def calculate_ber(bits, bits_hat):
    bits = np.asarray(bits)
    bits_hat = np.asarray(bits_hat)
    if bits.shape != bits_hat.shape:
        raise ValueError("bits and bits_hat must have the same shape")
    if bits.size == 0:
        raise ValueError("inputs cannot be empty")
    return float(np.count_nonzero(bits != bits_hat) / bits.size)


def calculate_alpha(y, x):
    y, x = _pair(y, x)
    return complex(np.vdot(x, y) / np.vdot(x, x).real)


def calculate_evm(y, x, compensate_gain=False):
    y, x = _pair(y, x)
    if compensate_gain:
        y = y / calculate_alpha(y, x)
    return float(np.sqrt(np.mean(np.abs(y - x) ** 2) / np.mean(np.abs(x) ** 2)))


def calculate_sndr(y, x):
    y, x = _pair(y, x)
    alpha = calculate_alpha(y, x)
    d = y - alpha * x
    return float(np.abs(alpha) ** 2 * np.mean(np.abs(x) ** 2) / np.mean(np.abs(d) ** 2))


def calculate_achievable_rate(sndr, block_length=None):
    rate = np.log2(1.0 + np.asarray(sndr, dtype=float))
    if block_length is not None:
        rate = (1.0 - 1.0 / block_length) * rate
    return float(rate) if rate.ndim == 0 else rate


class MetricAccumulator:
    def __init__(self, num_groups=1):
        self.num_groups = int(num_groups)
        self.sum_yx = np.zeros(self.num_groups, dtype=np.complex128)
        self.sum_xx = np.zeros(self.num_groups)
        self.sum_yy = np.zeros(self.num_groups)
        self.sum_err = np.zeros(self.num_groups)
        self.count = np.zeros(self.num_groups, dtype=np.int64)

    def update(self, y, x, groups=None):
        y, x = _pair(y, x)
        if groups is None:
            groups = np.zeros(x.size, dtype=np.int64)
        g = self.num_groups
        yx = y * np.conj(x)
        self.sum_yx += np.bincount(groups, yx.real, g) + 1j * np.bincount(groups, yx.imag, g)
        self.sum_xx += np.bincount(groups, np.abs(x) ** 2, g)
        self.sum_yy += np.bincount(groups, np.abs(y) ** 2, g)
        self.sum_err += np.bincount(groups, np.abs(y - x) ** 2, g)
        self.count += np.bincount(groups, minlength=g)

    @staticmethod
    def _finish(sum_yx, sum_xx, sum_yy, sum_err):
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = sum_yx / sum_xx
            signal = np.abs(alpha) ** 2 * sum_xx
            sndr = signal / (sum_yy - signal)
            evm = np.sqrt(sum_err / sum_xx)
        return alpha, sndr, evm

    def total(self):
        alpha, sndr, evm = self._finish(self.sum_yx.sum(), self.sum_xx.sum(), self.sum_yy.sum(), self.sum_err.sum())
        return complex(alpha), float(sndr), float(evm)

    def per_group(self):
        return self._finish(self.sum_yx, self.sum_xx, self.sum_yy, self.sum_err)
