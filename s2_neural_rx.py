"""
S2 - Train a lightweight neural receiver in Sionna and compare it with the
     classical baselines from S1 (same system, same channels, same LDPC code).

Steps
  1. train   : BCE on coded bits over random Eb/N0 and the training scenarios
  2. evaluate: coded BER/BLER vs Eb/N0 per scenario, overlaid on S1 curves
  3. cost    : parameters, MACs per slot, CPU latency per slot, optional ONNX export

Usage:
    python s2_neural_rx.py                       # full (GPU recommended)
    python s2_neural_rx.py --quick               # CPU smoke test
    python s2_neural_rx.py --eval-only --ckpt results/s2/neural_rx.pt
    python s2_neural_rx.py --width 32 --blocks 2 --tag tiny   # smaller model for S6
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import replace

from sionna.phy.utils import sim_ber
from sionna.phy.ofdm import LSChannelEstimator
from common import SysCfg, Link, set_seed, make_resource_grid
from neural_rx import NeuralRxCore, NeuralRx, count_params, count_macs, num_input_features
from s1_baselines import SCENARIOS, plot_scenario, snr_at_bler, LABELS


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(args):
    cfg = SysCfg()
    core = NeuralRxCore(num_rx_ant=cfg.num_rx_ant, num_bits_per_symbol=cfg.num_bits_per_symbol,
                        width=args.width, num_blocks=args.blocks, ls_input=args.ls_input)
    ls = LSChannelEstimator(make_resource_grid(cfg), interpolation_type="lin") if args.ls_input else None
    return NeuralRx(core, ls).to(device())


# --------------------------------------------------------------------------
def train(model, args):
    links = [Link(replace(SysCfg(), **SCENARIOS[s]), "neural", neural_rx=model, training=True)
             for s in args.train_scenarios]
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr / 20)
    log, t0 = [], time.time()
    model.train()
    for it in range(args.iters):
        link = links[it % len(links)]                     # round-robin over channel scenarios
        ebno = torch.empty(args.train_batch, device=device()).uniform_(args.train_ebno_min,
                                                                       args.train_ebno_max)
        c, llr = link(args.train_batch, ebno)
        loss = F.binary_cross_entropy_with_logits(llr.float(), c.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if it % args.log_every == 0 or it == args.iters - 1:
            rate = 1.0 - loss.item() / np.log(2.0)        # BMD rate (bits/bit), higher = better
            log.append(dict(iter=it, loss=loss.item(), bmd_rate=rate, t=time.time() - t0))
            print(f"it {it:6d}  loss {loss.item():.4f}  BMD rate {rate:.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    return log


# --------------------------------------------------------------------------
def evaluate(model, args, s1):
    ebno = np.array(s1["ebno_db"]) if s1 else np.arange(args.ebno_min, args.ebno_max + 1e-9, args.ebno_step)
    curves = {}
    for sc in args.eval_scenarios:
        print(f"\n=== eval neural | {sc} ===")
        link = Link(replace(SysCfg(), **SCENARIOS[sc]), "neural", neural_rx=model)
        with torch.no_grad():
            ber, bler = sim_ber(link, torch.tensor(ebno, dtype=torch.float32), batch_size=args.batch,
                                max_mc_iter=args.max_iter, num_target_block_errors=args.target_block_errors,
                                target_bler=1e-3, verbose=False)
        curves[sc] = dict(ber=ber.cpu().numpy().tolist(), bler=bler.cpu().numpy().tolist())
    return ebno.tolist(), curves


def get_s1(args):
    """Load S1 results, or compute LMMSE + perfect CSI (+LS) for the eval scenarios if missing."""
    path = os.path.join(args.s1_dir, "s1_results.json")
    if os.path.exists(path):
        s1 = json.load(open(path))
        if all(sc in s1["curves"] for sc in args.eval_scenarios):
            print("using S1 results from", path)
            return s1
    print("S1 results not found -> running baselines for eval scenarios")
    from s1_baselines import run as run_s1, parse as parse_s1
    a = parse_s1(["--scenarios", *args.eval_scenarios, "--out", args.s1_dir, "--quiet",
                  "--batch", str(args.batch), "--max-iter", str(args.max_iter),
                  "--target-block-errors", str(args.target_block_errors),
                  "--ebno-min", str(args.ebno_min), "--ebno-max", str(args.ebno_max),
                  "--ebno-step", str(args.ebno_step)])
    return run_s1(a)


# --------------------------------------------------------------------------
def cost_report(model, args):
    cfg = SysCfg()
    core = model.core.eval()
    S, Fq = cfg.num_ofdm_symbols, cfg.fft_size
    x = torch.randn(1, num_input_features(cfg.num_rx_ant, core.cfg["ls_input"]), S, Fq, device=device())
    with torch.no_grad():
        for _ in range(10): core(x)
        if device() == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); n = 50
        for _ in range(n): core(x)
        if device() == "cuda": torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t) / n * 1e3
    slot_ms = 15e3 / cfg.subcarrier_spacing  # NR slot = 1 ms at 15 kHz, 0.5 ms at 30 kHz
    rep = dict(params=count_params(core), macs_per_slot=count_macs(core, S, Fq),
               latency_ms_per_slot=lat_ms, latency_device=device() + " (PyTorch eager, batch 1)",
               slot_duration_ms=slot_ms, **core.cfg)
    if args.onnx:
        path = os.path.join(args.out, f"neural_rx_{args.tag}.onnx")
        try:
            torch.onnx.export(core.cpu(), x.cpu(), path, input_names=["feats"], output_names=["llr"],
                              dynamic_axes={"feats": {0: "batch"}, "llr": {0: "batch"}}, opset_version=17,
                              dynamo=False)
            rep["onnx"] = path
            print("exported", path)
        except Exception as e:  # keep going; export is a bonus here
            rep["onnx_error"] = repr(e)
            print("ONNX export failed:", e)
        core.to(device())
    return rep


def plot_training(log, out, tag):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    it = [r["iter"] for r in log]; rate = [r["bmd_rate"] for r in log]
    plt.figure(figsize=(5, 3.2)); plt.plot(it, rate)
    plt.xlabel("training iteration"); plt.ylabel("BMD rate (bit/bit)"); plt.grid(alpha=.3)
    plt.title("Neural receiver training"); plt.tight_layout()
    plt.savefig(os.path.join(out, f"s2_training_{tag}.png"), dpi=150); plt.close()


# --------------------------------------------------------------------------
def main(args):
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    model = build_model(args)
    ckpt = args.ckpt or os.path.join(args.out, f"neural_rx_{args.tag}.pt")
    print(f"model: width={args.width} blocks={args.blocks} params={count_params(model):,} device={device()}")

    if args.eval_only:
        model.load_state_dict(torch.load(ckpt, map_location=device())["state_dict"])
        log = []
    else:
        log = train(model, args)
        torch.save(dict(state_dict=model.state_dict(), core_cfg=model.core.cfg,
                        sys_cfg=json.loads(SysCfg().to_json()), args=vars(args)), ckpt)
        plot_training(log, args.out, args.tag)
        print("saved", ckpt)
    model.eval()

    s1 = get_s1(args)
    ebno, curves = evaluate(model, args, s1)

    # Overlay neural curves on the S1 plots and build a summary table
    rows = ["scenario,receiver,ebno_db_at_10pct_bler,gain_vs_lmmse_db,gap_to_perfect_csi_db"]
    for sc, c in curves.items():
        plot_scenario(s1, sc, args.out, extra={f"Neural RX ({args.tag})": (ebno, c["ber"], c["bler"], "C3-D")})
        base = s1["curves"][sc]
        lmmse = snr_at_bler(s1["ebno_db"], base["lmmse"]["bler"]) if "lmmse" in base else np.nan
        perf = snr_at_bler(s1["ebno_db"], base["perfect_csi"]["bler"]) if "perfect_csi" in base else np.nan
        for rx, cc in list(base.items()) + [("neural", c)]:
            s = snr_at_bler(s1["ebno_db"] if rx != "neural" else ebno, cc["bler"])
            rows.append(f"{sc},{rx},{s:.2f},{lmmse - s:.2f},{s - perf:.2f}")
    summary = "\n".join(rows) + "\n"
    open(os.path.join(args.out, f"s2_summary_{args.tag}.csv"), "w").write(summary)
    print("\n" + summary)

    cost = cost_report(model, args)
    print(json.dumps(cost, indent=1))
    json.dump(dict(ebno_db=ebno, curves=curves, cost=cost, train_log=log),
              open(os.path.join(args.out, f"s2_results_{args.tag}.json"), "w"), indent=1)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--tag", default="w64b4")
    p.add_argument("--train-scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--eval-scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--train-batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train-ebno-min", type=float, default=-2.0)
    p.add_argument("--train-ebno-max", type=float, default=22.0)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--ebno-min", type=float, default=0.0)
    p.add_argument("--ebno-max", type=float, default=24.0)
    p.add_argument("--ebno-step", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--target-block-errors", type=int, default=300)
    p.add_argument("--s1-dir", default="results/s1")
    p.add_argument("--out", default="results/s2")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--no-onnx", dest="onnx", action="store_false")
    p.add_argument("--no-ls-input", dest="ls_input", action="store_false",
                   help="ablation: network sees only y and N0 (no LS channel estimate); trains much slower")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    if a.quick:
        a.iters, a.train_batch, a.log_every = 300, 32, 50
        a.batch, a.max_iter, a.target_block_errors, a.ebno_step = 64, 4, 50, 4.0
    return a


if __name__ == "__main__":
    main(parse())
