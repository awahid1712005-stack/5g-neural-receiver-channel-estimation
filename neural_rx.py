"""
Lightweight convolutional neural OFDM receiver (channel estimation + equalisation +
demapping in one network), in the style of Ait Aoudia & Hoydis / Honkala et al. (DeepRx).

Split in two parts on purpose:
  * NeuralRxCore  - real-valued tensors only, no Sionna ops -> exports cleanly to
                    ONNX -> TensorRT (Jetson). Complex numbers are NOT supported by
                    ONNX/TensorRT, so real/imag go in as separate channels.
  * NeuralRx      - thin wrapper that converts Sionna's complex grid to the core's input.
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch, k=3, dilation=1):
        super().__init__()
        pad = dilation * (k // 2)
        # GroupNorm(1, C) = LayerNorm over (C,S,F); avoids BatchNorm train/eval mismatch
        self.n1 = nn.GroupNorm(1, ch)
        self.c1 = nn.Conv2d(ch, ch, k, padding=pad, dilation=dilation)
        self.n2 = nn.GroupNorm(1, ch)
        self.c2 = nn.Conv2d(ch, ch, k, padding=pad, dilation=dilation)
        self.act = nn.ReLU()

    def forward(self, x):
        z = self.c1(self.act(self.n1(x)))
        z = self.c2(self.act(self.n2(z)))
        return x + z


def num_input_features(num_rx_ant, ls_input):
    return (4 if ls_input else 2) * num_rx_ant + 1


class NeuralRxCore(nn.Module):
    """
    in : feats [B, C, S, F] with C = 2A+1 (Re y, Im y, log10 N0) or, if ls_input,
         C = 4A+1 (Re y, Im y, Re h_ls, Im h_ls, log10 N0), A = num_rx_ant
    out: llr   [B, num_bits_per_symbol, S, F]
    """

    def __init__(self, num_rx_ant=1, num_bits_per_symbol=4, width=64, num_blocks=4,
                 dilations=(1, 2, 3, 1), ls_input=True):
        super().__init__()
        cin = num_input_features(num_rx_ant, ls_input)
        self.inp = nn.Conv2d(cin, width, 3, padding=1)
        dil = [dilations[i % len(dilations)] for i in range(num_blocks)]
        self.blocks = nn.Sequential(*[ResBlock(width, dilation=d) for d in dil])
        self.out = nn.Conv2d(width, num_bits_per_symbol, 3, padding=1)
        self.cfg = dict(num_rx_ant=num_rx_ant, num_bits_per_symbol=num_bits_per_symbol,
                        width=width, num_blocks=num_blocks, dilations=list(dilations),
                        ls_input=ls_input)

    def forward(self, feats):
        return self.out(self.blocks(self.inp(feats)))


class NeuralRx(nn.Module):
    """Sionna-facing wrapper: (y complex [B,1,A,S,F], no) -> LLRs [B,1,1,S,F,bits].

    If the core uses ls_input, `ls_estimator` (a Sionna LSChannelEstimator with linear
    interpolation) is applied first. LS + linear interpolation is cheap and easy to
    reimplement on the Jetson outside TensorRT; feeding it to the network (as in DeepRx
    and NVIDIA's NRX) gives the CNN a phase reference and avoids a long training plateau.
    """

    def __init__(self, core: NeuralRxCore, ls_estimator=None):
        super().__init__()
        self.core = core
        self.ls = ls_estimator
        if core.cfg["ls_input"]:
            assert ls_estimator is not None, "ls_input=True needs an LSChannelEstimator"

    def features(self, y, no):
        b, _, a, s, f = y.shape
        no = torch.as_tensor(no, dtype=y.real.dtype, device=y.device)
        feats = [y[:, 0].real, y[:, 0].imag]                    # [B, A, S, F] each
        if self.core.cfg["ls_input"]:
            h_ls, _ = self.ls(y, no)                            # [B,1,A,1,1,S,F]
            h_ls = h_ls[:, 0, :, 0, 0]                          # [B, A, S, F]
            feats += [h_ls.real, h_ls.imag]
        no = no.reshape(-1, 1, 1, 1).expand(b, 1, s, f)
        return torch.cat(feats + [torch.log10(no)], dim=1)

    def forward(self, y, no):
        llr = self.core(self.features(y, no))                   # [B, bits, S, F]
        return llr.permute(0, 2, 3, 1)[:, None, None]           # [B,1,1,S,F,bits]


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_macs(core: NeuralRxCore, s, f):
    """Multiply-accumulates per slot (conv layers only; norms/ReLU are negligible)."""
    macs = 0
    for m in core.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            macs += kh * kw * m.in_channels * m.out_channels * s * f
    return macs
