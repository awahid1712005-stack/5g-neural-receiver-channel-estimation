# Neural Receiver vs. Classical Channel Estimation for 5G NR OFDM

Link-level simulations from our final year project (FYP) at NUST SEECS (National University
of Sciences and Technology, School of Electrical Engineering and Computer Science), built with
my teammates Suha Mariam and Asma Nasir Khalid and supervised by Dr Shehzad Younis. My part
was the Sionna simulations in this repository: the classical baselines, the neural receiver,
and the evaluation. The goal is to measure how much
a small convolutional neural receiver can recover of the performance lost to imperfect
channel estimation in a 5G New Radio (NR) orthogonal frequency-division multiplexing (OFDM)
link, and what it costs to run on an embedded GPU (NVIDIA Jetson).

Built with [Sionna](https://github.com/NVlabs/sionna) 2.2 (PyTorch backend).

![Block error rate curves](results/comparison/fig1_bler_curves.png)

## What is compared

| Receiver | Description |
|---|---|
| Perfect CSI | Genie channel state information (CSI), the lower bound |
| LS + nearest | Least squares (LS) estimate at pilots, nearest-neighbour interpolation |
| LS + linear | LS estimate with linear interpolation |
| LMMSE | Linear minimum mean square error estimation with the exact channel covariance (a strong baseline) |
| Neural receiver | Convolutional network taking the received grid, the LS estimate and the noise level, and outputting bit log-likelihood ratios (LLRs) |

## System setup

- 5G NR numerology: 30 kHz subcarrier spacing, 14 OFDM symbols (one 0.5 ms slot), 72 subcarriers (6 physical resource blocks)
- Pilots on OFDM symbols 2 and 11 (fixed sequence, so training and testing use the same pilots)
- 16-QAM (quadrature amplitude modulation), 5G LDPC (low-density parity-check) code, rate 1/2
- Single antenna at each end (SISO), 3.5 GHz carrier
- 3GPP tapped delay line (TDL) channels:
  - `tdla_slow`: TDL-A, 100 ns delay spread, 3 m/s
  - `tdlc_slow`: TDL-C, 300 ns delay spread, 3 m/s
  - `tdlc_fast`: TDL-C, 300 ns delay spread, 33 m/s (about 120 km/h)

## Results

Energy per bit to noise ratio (Eb/N0, in dB) needed to reach 10% block error rate (BLER). Lower is better.

| Scenario | Perfect CSI | LS + nearest | LS + linear | LMMSE | Neural | Neural gain vs. best LS | LS gap closed |
|---|---|---|---|---|---|---|---|
| TDL-A, slow | 12.59 | 15.49 | 16.53 | 13.41 | 13.69 | +1.79 dB | 62% |
| TDL-C, slow | 12.11 | 16.06 | 14.83 | 11.93 | 12.78 | +2.05 dB | 75% |
| TDL-C, fast | 10.56 | did not reach 10% | 14.33 | 12.08 | 12.51 | +1.82 dB | 48% |

**How reliable these numbers are.** They come from a reduced run sized for a laptop CPU:
Eb/N0 points 4 dB apart, a few hundred coded blocks per point for the classical receivers,
and 4,000 training iterations for the neural receiver (the script's default is 20,000). The
10% BLER values are interpolated between points 4 dB apart, so differences below about
0.5 dB are within simulation noise. The clearest sign is the TDL-C slow row, where LMMSE
(11.93 dB) appears 0.18 dB better than perfect CSI (12.11 dB). That cannot happen
physically. At 12 dB, LMMSE measured 9.8% BLER and perfect CSI 10.9%, a difference of only
3 block errors out of 256. A full run with the default settings (2 dB steps, up to
300 block errors per point) is the next step and will tighten these values.

Main findings:

- The neural receiver beats both LS receivers by about 1.8 to 2.1 dB in every scenario
  and closes 48 to 75% of the gap between LS and perfect CSI.
- It comes within about 0.3 to 0.9 dB of LMMSE. LMMSE here is given the exact channel statistics,
  which a real receiver does not have, so this is the fair upper benchmark.
- Giving the network the LS estimate as an input matters. Without it, training stalls
  (BMD rate of about 0.12 after 1,000 iterations, against about 0.65 after 250 iterations with it).

Model cost (width 32, 2 residual blocks): 39,876 parameters, about 39.8 million
multiply-accumulate operations (MACs) per slot, 1.8 ms per slot on a laptop CPU in PyTorch.
The model is exported to ONNX (Open Neural Network Exchange) for TensorRT deployment on the Jetson.

| | |
|---|---|
| ![Required SNR](results/comparison/fig2_required_snr.png) | ![Gap closed](results/comparison/fig4_gap_closed.png) |

## Repository layout

| File | Purpose |
|---|---|
| `common.py` | System configuration (`SysCfg`) and the end-to-end link: transmitter, 3GPP TDL channel, selectable receiver |
| `s1_baselines.py` | Stage 1: bit error rate (BER) and BLER vs. Eb/N0 for the classical receivers |
| `neural_rx.py` | Neural receiver model (real-valued, ONNX and TensorRT friendly) |
| `s2_neural_rx.py` | Stage 2: trains the neural receiver, evaluates it, reports parameters, MACs and latency, exports ONNX |
| `make_comparison_figs.py` | Builds the comparison figures and table in `results/comparison/` |
| `run_on_colab.ipynb` | Runs everything on a free Google Colab GPU |
| `results/` | Saved figures, summaries, logs and the trained model (`.pt` and `.onnx`) |

## How to run

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # install a CUDA build of PyTorch first if you have a GPU

python s1_baselines.py                                   # classical baselines
python s2_neural_rx.py --width 32 --blocks 2 --tag w32b2 # train and evaluate the neural receiver
python s2_neural_rx.py --eval-only --ckpt results/s2/neural_rx_w32b2.pt
python make_comparison_figs.py                           # comparison figures
```

Add `--quick` to any script for a few-minute CPU smoke test. Its results are not meaningful.

## Known simplifications

1. The channel is applied in the frequency domain: perfect time and frequency synchronisation,
   no inter-symbol interference, no carrier frequency offset.
2. No hardware impairments (phase noise, IQ imbalance, power amplifier nonlinearity, quantisation).
3. Single user, single antenna, fixed modulation and coding.
4. One model is trained on all three scenarios.

## Next steps

- Generalisation: train on one channel model and test on another.
- Pilot density: fewer pilot symbols, where LMMSE assumptions get weaker.
- Accuracy vs. cost sweep over model width and depth, then TensorRT FP16 latency on the Jetson.
- Over-the-air tests with software-defined radios (SDRs).

## License

MIT. See [LICENSE](LICENSE).
