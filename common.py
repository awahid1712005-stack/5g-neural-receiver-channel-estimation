"""
Shared link-level setup for S1 (classical baselines) and S2 (neural receiver).

Sionna 2.x (PyTorch backend). One transmitter, one receiver (SISO by default,
matching a single-channel SDR such as an ADALM-Pluto; set num_rx_ant=2 for a
B210 with two RX chains). LDPC-coded, 5G-NR-style OFDM grid, 3GPP TDL channels.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json
import numpy as np
import torch
import torch.nn as nn

import sionna.phy
from sionna.phy import Block
from sionna.phy.mapping import BinarySource, Mapper
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (ResourceGrid, ResourceGridMapper, ResourceGridDemapper,
                             LSChannelEstimator, LMMSEChannelEstimator, LinearDetector,
                             RemoveNulledSubcarriers, tdl_freq_cov_mat, tdl_time_cov_mat)
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.utils import ebnodb2no


# --------------------------------------------------------------------------
# System configuration
# --------------------------------------------------------------------------
@dataclass
class SysCfg:
    # OFDM numerology (5G NR, 30 kHz SCS, 1 slot = 14 symbols = 0.5 ms)
    fft_size: int = 72                 # 6 PRBs x 12 subcarriers (small: SDR/Jetson friendly)
    num_ofdm_symbols: int = 14
    subcarrier_spacing: float = 30e3
    cyclic_prefix_length: int = 6
    pilot_ofdm_symbol_indices: List[int] = field(default_factory=lambda: [2, 11])
    carrier_frequency: float = 3.5e9   # n78; change to your SDR frequency (e.g. 2.4e9)
    num_rx_ant: int = 1
    # Modulation and coding
    num_bits_per_symbol: int = 4       # 16-QAM (2 = QPSK)
    coderate: float = 0.5
    # Channel
    tdl_model: str = "C"               # 3GPP TDL-A/B/C (NLOS) or D/E (LOS)
    delay_spread: float = 100e-9       # seconds
    speed: float = 3.0                 # m/s (3 m/s ~ 11 km/h)

    def to_json(self):
        return json.dumps(asdict(self), indent=2)


PILOT_SEED = 1234  # fixed pilot sequence: TX, every receiver and the OTA testbed must agree


def make_resource_grid(cfg: SysCfg) -> ResourceGrid:
    rg = ResourceGrid(num_ofdm_symbols=cfg.num_ofdm_symbols,
                      fft_size=cfg.fft_size,
                      subcarrier_spacing=cfg.subcarrier_spacing,
                      num_tx=1, num_streams_per_tx=1,
                      cyclic_prefix_length=cfg.cyclic_prefix_length,
                      pilot_pattern="kronecker",
                      pilot_ofdm_symbol_indices=cfg.pilot_ofdm_symbol_indices)
    # Sionna's Kronecker pattern draws *random* QPSK pilots every time a grid is built.
    # Replace them by a deterministic QPSK sequence so that separately constructed grids
    # (training link, evaluation link, LS estimator inside the neural RX, the SDR
    # transmitter script later) all use identical pilots.
    pp = rg.pilot_pattern
    shape = tuple(pp.pilots.shape)
    rng = np.random.default_rng(PILOT_SEED)
    qpsk = (rng.choice([-1.0, 1.0], shape) + 1j * rng.choice([-1.0, 1.0], shape)) / np.sqrt(2)
    pp.pilots = qpsk.astype(np.complex64)
    return rg


def get_pilots(cfg: SysCfg) -> np.ndarray:
    """Pilot symbols [num_pilots] for export to the SDR transmitter / Jetson receiver."""
    return make_resource_grid(cfg).pilot_pattern.pilots.cpu().numpy().reshape(-1)


# --------------------------------------------------------------------------
# End-to-end link: TX -> TDL channel -> selectable receiver
# --------------------------------------------------------------------------
RECEIVERS = ["perfect_csi", "ls_nn", "ls_lin", "lmmse", "neural"]


class Link(Block):
    """
    receiver : one of RECEIVERS
    neural_rx: an nn.Module mapping (y, no) -> LLRs on the full grid (only for "neural")
    test_cfg : optional SysCfg describing the *channel* to simulate. Lets you test a
               receiver (and LMMSE covariances) designed for cfg on a different channel
               -> this is how S3 (mismatch/generalization) will reuse this class.
    """

    def __init__(self, cfg: SysCfg, receiver: str, neural_rx: Optional[nn.Module] = None,
                 test_cfg: Optional[SysCfg] = None, training: bool = False):
        super().__init__()
        assert receiver in RECEIVERS, receiver
        self.cfg, self.receiver, self.training_mode = cfg, receiver, training
        ch = test_cfg or cfg
        self.rg = make_resource_grid(cfg)
        self.sm = StreamManagement(np.array([[1]]), 1)
        self.n = int(self.rg.num_data_symbols * cfg.num_bits_per_symbol)
        self.k = int(self.n * cfg.coderate)

        # Transmitter
        self.source = BinarySource()
        self.encoder = LDPC5GEncoder(self.k, self.n)
        self.mapper = Mapper("qam", cfg.num_bits_per_symbol)
        self.rg_mapper = ResourceGridMapper(self.rg)

        # Channel (frequency domain; assumes CP > delay spread and perfect sync,
        # i.e. the idealised case. S5 adds CFO/STO/phase-noise impairments.)
        self.tdl = TDL(model=ch.tdl_model, delay_spread=ch.delay_spread,
                       carrier_frequency=ch.carrier_frequency,
                       min_speed=ch.speed, max_speed=ch.speed, num_rx_ant=cfg.num_rx_ant)
        self.channel = OFDMChannel(self.tdl, self.rg, return_channel=True)
        self.remove_nulled = RemoveNulledSubcarriers(self.rg)

        # Receivers
        self.ls_nn = LSChannelEstimator(self.rg, interpolation_type="nn")
        self.ls_lin = LSChannelEstimator(self.rg, interpolation_type="lin")
        # LMMSE uses covariances of the *design* channel (cfg), not the test channel
        r_f = tdl_freq_cov_mat(cfg.tdl_model, cfg.subcarrier_spacing, cfg.fft_size, cfg.delay_spread)
        r_t = tdl_time_cov_mat(cfg.tdl_model, cfg.speed, cfg.carrier_frequency,
                               self.rg.ofdm_symbol_duration, cfg.num_ofdm_symbols)
        self.lmmse_est = LMMSEChannelEstimator(self.rg, r_t, r_f, order="f-t")
        self.detector = LinearDetector("lmmse", "bit", "app", self.rg, self.sm,
                                       constellation_type="qam",
                                       num_bits_per_symbol=cfg.num_bits_per_symbol)
        self.neural_rx = neural_rx
        self.rg_demapper = ResourceGridDemapper(self.rg, self.sm)
        self.decoder = LDPC5GDecoder(self.encoder, hard_out=True)

    def call(self, batch_size, ebno_db):
        cfg = self.cfg
        no = ebnodb2no(ebno_db, cfg.num_bits_per_symbol, cfg.coderate, self.rg)
        no = torch.as_tensor(no, device=self.device)
        if no.dim() == 1:                        # per-example SNR (training)
            no_ch = no[:, None, None, None, None]
        else:
            no_ch = no

        # During training we skip LDPC and train on coded bits (as in Sionna NRX tutorial)
        if self.training_mode:
            c = self.source([batch_size, 1, 1, self.n])
        else:
            b = self.source([batch_size, 1, 1, self.k])
            c = self.encoder(b)
        x = self.mapper(c)
        x_rg = self.rg_mapper(x)
        y, h = self.channel(x_rg, no_ch)

        if self.receiver == "neural":
            llr_grid = self.neural_rx(y, no)                  # [B, 1, 1, S, F, bits]
            llr = self.rg_demapper(llr_grid)                   # data REs only
            llr = llr.reshape(batch_size, 1, 1, self.n)
        else:
            if self.receiver == "perfect_csi":
                h_hat = self.remove_nulled(h)
                err_var = torch.zeros_like(h_hat.real)
            elif self.receiver == "ls_nn":
                h_hat, err_var = self.ls_nn(y, no)
            elif self.receiver == "ls_lin":
                h_hat, err_var = self.ls_lin(y, no)
            else:
                h_hat, err_var = self.lmmse_est(y, no)
            llr = self.detector(y, h_hat, err_var, no)

        if self.training_mode:
            return c, llr
        return b, self.decoder(llr)


def set_seed(seed=42):
    sionna.phy.config.seed = seed
    torch.manual_seed(seed)
    np.random.seed(seed)
