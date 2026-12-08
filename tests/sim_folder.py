"""A small synthetic simulation folder for the `anb.analysis` tests, written with `Testbed.save_ensemble`.

What it holds (all on the paper's time structure, T = 200, pressure at t = 101…150):

- the paper base (`link_prob 0.1`, N = 100), ensemble runs of the four BN configs × s ∈ {0, 1, 4} × seeds {0, 1, 2},
  with two deliberate gaps (`GAPS`): no `adaptive2static` at s = 1, and `staticlow` at s = 4 for seed 0 only;
- one detailed run: adaptive, s = 4, seed 2 (Fig. 2's example simulation);
- one M/N/τ variant (`VARIANT`: M = 6, N = 50, τ = 2), adaptive at s = 4: ensemble seeds {0, 1} and detailed seed 2;
- one non-paper base (`link_prob 0.2`), adaptive at s = 4: ensemble seeds {0, 1} and detailed seed 2;
- social adaptation (`SOCIAL`), adaptive at s = 4, ensemble seed 1 only: μ ∈ {0.005, 0.2} for the paper base (Fig. 6's
  example μ values) and μ = 0.2 for the M/N/τ variant;
- Fig. A8's single-parameter variants of the paper base (`SENSITIVITY`), staticlow, statichigh and adaptive at s = 4,
  seed 0: the M row and the N row complete (M ∈ {5, 15}; N ∈ {50, 200} with p = 10/N), the τ row only half (τ = 2,
  no τ = 10);
- stray files that don't follow the naming scheme (`STRAY`).

Run as a script (`python tests/sim_folder.py OUT_DIR`) to build it in a fresh interpreter, which `conftest.py`
does when the parent runs with `NUMBA_DISABLE_JIT=1` (the kernel would take minutes per run without the JIT).

`build_adaptive` makes the pair of folders the adaptive analysis (`anb.analysis.adaptive`) reads, a small setup of its
own (`ADAPTIVE_ENV`: link_prob 0.2, M = 5, N = 40, so a run takes a fraction of a second): a folder of adaptive-network
runs, one per variant of `ADAPTIVE_VARIANTS` × s ∈ {0, 2, 4} × seeds 0–5 (BN config `adaptive`), and a baseline
folder of static runs of the same setup (BN configs `adaptive` and `staticlow`). The adaptive folder also has detailed
runs at s = 2 (`DETAILED_ADAPTIVE`: `homophilic` seeds 0-2, `strength` seeds 0-1) and two static detailed ones
(`DETAILED_STATIC`), the input of the trajectories. `python tests/sim_folder.py OUT_DIR
adaptive` builds `OUT_DIR/main` and `OUT_DIR/baseline`.
"""

import sys
from pathlib import Path

from anb.agents import ANBAgent
from anb.model import ModelSpec
from anb.networks import AdaptiveNetwork, ErdosRenyiNetwork
from anb.testbed import PressureSchedule, Testbed, TestbedConfig

CONFIGS = {  # (init_w, eps, mu, fixedBNat100), as in docu/analysis-package.md
    "staticlow": (0.2, 0.0, 0.0, False),
    "statichigh": (0.8, 0.0, 0.0, False),
    "adaptive2static": (0.2, 1.0, 0.0, True),
    "adaptive": (0.2, 1.0, 0.0, False),
}
PRESSURES = (0, 1, 4)
SEEDS = (0, 1, 2)
GAPS = {("adaptive2static", 1): (), ("staticlow", 4): (0,)}  # (config, s) → the seeds that do exist
DETAILED = dict(config="adaptive", s=4, seed=2)
VARIANT = dict(M=6, N=50, tau=2)
OTHER_LINK_PROB = 0.2
SOCIAL = dict(mus=(0.005, 0.2), variant_mus=(0.2,), seed=1)
SENSITIVITY = (dict(M=5), dict(M=15), dict(N=50, link_prob=0.2), dict(N=200, link_prob=0.05), dict(tau=2))
SENSITIVITY_CONFIGS = ("staticlow", "statichigh", "adaptive")
STRAY = ("notes.csv", "detailed/sim_typo_fixedBNatt100.csv")

ADAPTIVE_ENV = dict(link_prob=0.2, M=5, N=40)
ADAPTIVE_VARIANTS = {  # label (anb.analysis.adaptive.variant_label) → AdaptiveNetwork parameters
    "homophilic": {},
    "strength": dict(budget="strength"),
    "strength·null": dict(budget="strength", null=True),
    "strength·wmin0.2": dict(budget="strength", w_min=0.2),
    "homophilic·rewire100": dict(rewire_until=100),  # the control of F5: rewiring stops at the onset of the pressure
}
ADAPTIVE_PRESSURES = (0, 2, 4)
DETAILED_ADAPTIVE = {"homophilic": (0, 1, 2), "strength": (0, 1)}  # variant → detailed seeds (s = `DETAILED_PRESSURE`)
DETAILED_STATIC = (0, 1)  # detailed static runs of the `adaptive` config, in `main/detailed`, as the real sweep has them
DETAILED_PRESSURE = 2
ADAPTIVE_SEEDS = tuple(range(6))
BASELINE_CONFIGS = ("adaptive", "staticlow")


def testbed(config="adaptive", s=4, *, link_prob=0.1, M=10, N=100, tau=1, detail=False, mu=None) -> Testbed:
    """One config's testbed; `mu` replaces the config's μ."""
    init_w, eps, config_mu, fixed = CONFIGS[config]
    mu = config_mu if mu is None else mu
    agent = ANBAgent(beta=3.0, eps=eps, mu=mu, init_w=init_w, learning_until=101 if fixed else None, tau=tau,
                     n_beliefs=M)
    spec = ModelSpec(agent, ErdosRenyiNetwork, {"link_prob": link_prob}, n_agents=N, rho=1 / 3)
    return Testbed(spec, TestbedConfig(PressureSchedule.single_event(s), detail=detail))


def build(out_dir) -> Path:
    out_dir = Path(out_dir)
    for config in CONFIGS:
        for s in PRESSURES:
            testbed(config, s).save_ensemble(GAPS.get((config, s), SEEDS), out_dir)
    detailed = dict(DETAILED)
    seed = detailed.pop("seed")
    testbed(**detailed, detail=True).save_ensemble([seed], out_dir)
    for kwargs in (VARIANT, dict(link_prob=OTHER_LINK_PROB)):
        testbed("adaptive", 4, **kwargs).save_ensemble([0, 1], out_dir)
        testbed("adaptive", 4, **kwargs, detail=True).save_ensemble([2], out_dir)
    for mus, kwargs in ((SOCIAL["mus"], {}), (SOCIAL["variant_mus"], VARIANT)):
        for mu in mus:
            testbed("adaptive", 4, mu=mu, **kwargs).save_ensemble([SOCIAL["seed"]], out_dir)
    for kwargs in SENSITIVITY:
        for config in SENSITIVITY_CONFIGS:
            testbed(config, 4, **kwargs).save_ensemble([0], out_dir)
    for name in STRAY:
        (out_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / name).write_text("t,id\n")
    return out_dir


def adaptive_testbed(config="adaptive", s=4, network=None, detail=False, **network_kwargs) -> Testbed:
    """A testbed of the `ADAPTIVE_ENV` setup: a static ER network, or an `AdaptiveNetwork` with `network_kwargs`."""
    init_w, eps, mu, fixed = CONFIGS[config]
    agent = ANBAgent(beta=3.0, eps=eps, mu=mu, init_w=init_w, learning_until=101 if fixed else None, tau=1,
                     n_beliefs=ADAPTIVE_ENV["M"])
    kwargs = {"link_prob": ADAPTIVE_ENV["link_prob"], **network_kwargs}
    spec = ModelSpec(agent, network or ErdosRenyiNetwork, kwargs, n_agents=ADAPTIVE_ENV["N"], rho=1 / 3)
    return Testbed(spec, TestbedConfig(PressureSchedule.single_event(s), detail=detail))


def build_adaptive(out_dir) -> tuple[Path, Path]:
    """`out_dir/main` (the adaptive-network runs) and `out_dir/baseline` (the static ones); both paths."""
    main, baseline = Path(out_dir) / "main", Path(out_dir) / "baseline"
    for s in ADAPTIVE_PRESSURES:
        for kwargs in ADAPTIVE_VARIANTS.values():
            adaptive_testbed("adaptive", s, AdaptiveNetwork, **kwargs).save_ensemble(ADAPTIVE_SEEDS, main)
        for config in BASELINE_CONFIGS:
            adaptive_testbed(config, s).save_ensemble(ADAPTIVE_SEEDS, baseline)
    for variant, seeds in DETAILED_ADAPTIVE.items():  # every step, for the trajectories (F1)
        adaptive_testbed("adaptive", DETAILED_PRESSURE, AdaptiveNetwork, True, **ADAPTIVE_VARIANTS[variant]).save_ensemble(seeds, main)
    adaptive_testbed("adaptive", DETAILED_PRESSURE, None, True).save_ensemble(DETAILED_STATIC, main)
    return main, baseline


def build_paper_adaptive(out_dir, seeds=range(6), s=2) -> tuple[Path, Path]:
    """`out_dir/main` (homophilic `AdaptiveNetwork` runs) and `out_dir/baseline` (static) in the paper's own setup
    (link probability 0.1, M = 10, N = 100) at one pressure: the smallest folder `base=PAPER` finds adaptive runs in."""
    main, baseline = Path(out_dir) / "main", Path(out_dir) / "baseline"
    agent = ANBAgent(beta=3.0, eps=1.0, mu=0.0, init_w=0.2, learning_until=None, tau=1, n_beliefs=10)
    for network, folder in ((AdaptiveNetwork, main), (ErdosRenyiNetwork, baseline)):
        spec = ModelSpec(agent, network, {"link_prob": 0.1}, n_agents=100, rho=1 / 3)
        Testbed(spec, TestbedConfig(PressureSchedule.single_event(s))).save_ensemble(seeds, folder)
    return main, baseline


if __name__ == "__main__":
    if sys.argv[2:] == ["paper"]:
        build_paper_adaptive(sys.argv[1])
    elif sys.argv[2:] == ["adaptive"]:
        build_adaptive(sys.argv[1])
    else:
        build(sys.argv[1])
