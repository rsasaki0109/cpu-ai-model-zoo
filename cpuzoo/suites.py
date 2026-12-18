"""Benchmark suites: named lists of runs. Budgets are wall-clock training seconds.

Every model in a suite gets the *same* budget on the same task, so the leaderboard
answers "what is the best model I can train on this CPU in N seconds?"
"""
from __future__ import annotations

VISION = ["mlp", "lenet5", "resnet8", "mobilenetv2_tiny", "convmixer_tiny", "looped_convmixer", "airnet",
          "vit_tiny", "vit_tiny_bitnet", "kmeans_ridge"]
LMS = ["ngram", "lstm", "mingru", "retnet", "gated_retnet", "mamba", "rwkv7", "gpt_nano", "looped_gpt",
       "gpt_nano_bitnet"]
ALGO = ["gru_algo", "transformer_algo", "looped_transformer_algo", "trm_algo"]
WORLD = ["conv_wm", "rssm_wm", "transformer_wm", "jepa_wm", "tdmpc_wm"]


def _runs(task, models, budget, **kw):
    return [dict(task=task, model=m, budget=budget, **kw) for m in models]


DYN = ["dyn_linear", "dyn_sindy", "dyn_sindy_implicit", "dyn_mlp", "dyn_ensemble"]

SUITES = {
    # seconds-long sanity check on procedural data (no downloads) -- used by CI
    "smoke": (
        _runs("shapes", ["lenet5", "looped_convmixer", "kmeans_ridge"], 5, task_kwargs={"n_train": 2000})
        + _runs("synthetic_text", ["ngram", "mingru", "looped_gpt"], 5)
        + _runs("parity", ["looped_transformer_algo", "trm_algo"], 5)
        + _runs("ballroom", ["conv_wm", "jepa_wm"], 5, task_kwargs={"n_train": 500})
    ),
    # ~15 min, small downloads (MNIST, TinyShakespeare): the cross-machine comparison suite
    # used by `cpuzoo contribute`. Changing it invalidates community results -- add, don't edit.
    "reference": (
        _runs("mnist", ["lenet5", "resnet8", "airnet", "kmeans_ridge"], 60)
        + _runs("tinyshakespeare", ["ngram", "gpt_nano", "mingru", "lstm"], 120)
        + _runs("ballroom", ["tdmpc_wm"], 120)
    ),
    "mnist": _runs("mnist", VISION, 60),
    "fashion_mnist": _runs("fashion_mnist", VISION, 60),
    "cifar10": _runs("cifar10", VISION, 180),
    "tinyshakespeare": _runs("tinyshakespeare", LMS, 300),
    # larger tasks in the same CPU-minutes class: does what holds on small data still hold?
    "tinystories": _runs("tinystories", LMS, 300),
    "tinystories_bpe": _runs("tinystories_bpe", LMS, 300),
    # vocabulary scaling: the strongest models of each family at a 4096-token BPE
    "tinystories_bpe4k": _runs("tinystories_bpe4k", ["ngram", "gpt_nano", "gated_retnet", "mamba", "rwkv7",
                                                     "gpt_nano_adaptive", "gated_retnet_adaptive", "mamba_adaptive",
                                                     "rwkv7_adaptive"], 300),
    "tinystories_bpe8k": _runs("tinystories_bpe8k", ["ngram", "gpt_nano", "gated_retnet", "mamba", "rwkv7",
                                                     "gpt_nano_adaptive", "gated_retnet_adaptive", "mamba_adaptive",
                                                     "rwkv7_adaptive"], 300),
    "tiny_imagenet": _runs("tiny_imagenet", VISION, 300),
    "addition": _runs("addition", ALGO, 180),
    "parity": _runs("parity", ALGO, 60),
    "ballroom": _runs("ballroom", WORLD, 180),
    # robotics: learn cart-pole dynamics from logged data, then swing it up with CEM MPC
    "cartpole": _runs("cartpole", DYN, 30),
    "cartpole_few": _runs("cartpole_few", DYN, 30),
    "arm_reach": _runs("arm_reach", DYN, 30),
    "arm_reach_few": _runs("arm_reach_few", DYN, 30),
    # constant mass matrix: implicit SINDy reduces to plain SINDy, so it is left out
    "quad_hover": _runs("quad_hover", [m for m in DYN if m != "dyn_sindy_implicit"], 30),
    "quad_hover_few": _runs("quad_hover_few", [m for m in DYN if m != "dyn_sindy_implicit"], 30),
    # robotics: LiDAR navigation in unseen rooms by behaviour cloning
    "lidar_nav": _runs("lidar_nav", ["goal_greedy", "map_planner", "bc_mlp", "bc_cnn", "bc_gru", "bc_mlp_dagger", "bc_cnn_dagger", "bc_gru_dagger"], 120),
    "line_follow": _runs("line_follow", ["line_classic", "line_mlp", "line_cnn_s", "line_cnn"], 120),
    "line_drive": _runs("line_drive", ["steer_cnn_s", "steer_cnn", "steer_gru"], 120),
    "line_drive_rand": _runs("line_drive_rand", ["steer_cnn_s", "steer_cnn", "steer_gru"], 120),
    "lidar_nav_traps": _runs("lidar_nav_traps", ["goal_greedy", "map_planner", "bc_mlp", "bc_cnn", "bc_gru", "bc_mlp_dagger", "bc_cnn_dagger", "bc_gru_dagger"], 120),
    # deployment backends: eager vs dynamic int8 vs ONNX Runtime (fp32 / int8) on trained models
    "deploy": (_runs("mnist", VISION, 60, deploy=True, tag="deploy")
               + _runs("tinyshakespeare", [m for m in LMS if m != "ngram"], 120, deploy=True, tag="deploy")),
    # accuracy-vs-time curves for a few representative models
    "cifar10_scaling": [dict(task="cifar10", model=m, budget=b) for m in ("resnet8", "airnet", "convmixer_tiny")
                        for b in (60, 120, 600)],
}
SUITES["all"] = (SUITES["mnist"] + SUITES["fashion_mnist"] + SUITES["cifar10"] + SUITES["tinyshakespeare"]
                 + SUITES["tinystories"] + SUITES["tinystories_bpe"] + SUITES["tinystories_bpe4k"]
                 + SUITES["tinystories_bpe8k"]
                 + SUITES["tiny_imagenet"]
                 + SUITES["addition"] + SUITES["parity"] + SUITES["ballroom"]
                 + SUITES["cartpole"] + SUITES["cartpole_few"] + SUITES["arm_reach"] + SUITES["arm_reach_few"]
                 + SUITES["quad_hover"] + SUITES["quad_hover_few"]
                 + SUITES["lidar_nav"] + SUITES["lidar_nav_traps"] + SUITES["line_follow"] + SUITES["line_drive"] + SUITES["line_drive_rand"])
