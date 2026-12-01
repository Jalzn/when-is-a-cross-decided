#!/usr/bin/env python3
"""Adendo 06: Decomposição tática do ganho limpo (Parte A) e robustez no alvo y_shot (Parte B).

Etapas:
  - `plan`: valida alinhamento `bank_row`/`y_shot`, roda testes de perturbação bloqueantes
    em cada sub-braço da Parte A e testes de construção da Parte B, e gera `plan.json`.
  - `work`: executa células pendentes (CPU para LR em `sequence_tabular`; GPU H100 exclusiva
    sequencial para TabICLv2 em vista compacta `D`).
  - `collect`: reúne predições em `predictions.parquet`, `cells.csv` e `coverage.json`.

Importa sem alterar os módulos congelados. Só grava nesta pasta exclusiva.
"""
from __future__ import annotations

import os

for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_key] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import contextlib
import fcntl
import gc
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
RUNS = ROOT / "experiments/15-temporal-models/runs"
ADDENDUM_MAIN = ROOT / "experiments/15-temporal-models/BALLFREE_PROTOCOL_ADENDO06.md"
ADDENDUM_LOCAL = RUN / "BALLFREE_PROTOCOL_ADENDO06.md"
ADDENDUM = ADDENDUM_MAIN if ADDENDUM_MAIN.exists() else ADDENDUM_LOCAL

P_REF = RUNS / "20261101-pl-four-cut-01"
G_SRC = RUNS / "20261101-sequences-exploration-01"
G_REF = RUNS / "20261101-sequences-training-01"
TAB_REF = RUNS / "20261108-tabular-foundation-01"
TC_REF = RUNS / "20261108-tabicl-time-compact-01"
ADENDO03_REF = RUNS / "20261124-ball-arms-all-01"
LOCK = ROOT / ".locks/ssac27-h100.lock"
OUT = Path(os.environ.get("ADENDO06_OUT", RUN))

V0 = 17.893885990262138  # m/s, congelado no adendo 02 / 03 / 06
K = np.arange(-10, 4)
K0 = int(np.flatnonzero(K == 0)[0])
POST = K > 0
TOL = 1e-9

BALL_CH = [0, 1, 32, 33]
AROUND_CH = [2, 3, 4, 5, 6, 34, 35, 36, 37, 38]

# Canais espaciais limpos pós-batida (valores 0..31; máscaras = +32)
ATTACK_CH = [7, 12, 17, 22, 27]
DEFENSE_CH = [8, 13, 18, 23, 28]
PITCH_CONTROL_CH = [11, 16, 21, 26, 31]
CLEAN_25_CH = list(range(7, 32))

PART_A_ALLOWED: dict[str, list[int]] = {
    "post_attack_only": ATTACK_CH,
    "post_defense_only": DEFENSE_CH,
    "post_pitch_control_only": PITCH_CONTROL_CH,
    "post_attack_and_defense": sorted(ATTACK_CH + DEFENSE_CH),
    "strike_frozen": CLEAN_25_CH,
}

PART_A_SUBARMS = list(PART_A_ALLOWED.keys())
PART_B_ARMS = ["ref", "strike_frozen", "line_dir", "line_xy"]

CUTS = {"p0p0": 0.0, "p0p2": 0.2, "p0p6": 0.6}
FRONTS = {"P": 1, "G": 5}
ESTIMATORS = [
    {"family": "lr", "view": "sequence_tabular", "seeds": [42], "device": "cpu"},
    {"family": "tabicl", "view": "D", "seeds": [42], "device": "gpu"},
]

FROZEN = {
    "pl_runner": P_REF / "runner.py",
    "pl_representation": P_REF / "representation.py",
    "pl_config": P_REF / "config.json",
    "pl_cohort": P_REF / "cohort.parquet",
    "pl_p0p0": P_REF / "data_p0p0.npz",
    "pl_p0p2": P_REF / "data_p0p2.npz",
    "pl_p0p6": P_REF / "data_p0p6.npz",
    "g_bank": G_SRC / "sequence_bank.npz",
    "g_cohort": G_SRC / "cohort.parquet",
    "g_config": G_SRC / "config.json",
    "g_representation": G_SRC / "representation.py",
    "g_train_config": G_REF / "config.json",
    "tabicl_config": TAB_REF / "config.json",
    "tabicl_pipeline": TAB_REF / "pipeline.py",
    "tc_views": TC_REF / "views.py",
    "tc_pipeline": TC_REF / "pipeline.py",
    "tc_config": TC_REF / "config.json",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def dump(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=lambda a: a.item() if isinstance(a, np.generic) else str(a),
        )
        + "\n"
    )
    tmp.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_modules: dict = {}


def frozen(name: str):
    if name not in _modules:
        if name == "runner":
            sys.path.insert(0, str(P_REF))
            _modules[name] = load_module("frozen_pl_runner", P_REF / "runner.py")
        elif name == "views":
            _modules[name] = load_module("frozen_tc_views", TC_REF / "views.py")
        elif name == "tabicl":
            frozen("runner")
            sys.path.append(str(TC_REF))
            _modules[name] = load_module("frozen_tc_pipeline", TC_REF / "pipeline.py")
    return _modules[name]


# ----------------------------------------------------------------------- entradas
def load_front(front: str, cuts: list[str] | None = None):
    """Carrega cohort (com y_success e y_shot validados) e tensores canônicos (N, 14, 66)."""
    rep = frozen("runner").rep
    use_cuts = list(CUTS) if cuts is None else list(cuts)
    g_cohort = pd.read_parquet(G_SRC / "cohort.parquet")
    if front == "P":
        cohort = pd.read_parquet(P_REF / "cohort.parquet").copy()
        idx = cohort["bank_row"].to_numpy()
        g_matched = g_cohort.iloc[idx].reset_index(drop=True)
        assert (cohort["anonymous_cross_id"].to_numpy() == g_matched["anonymous_cross_id"].to_numpy()).all()
        assert (cohort["source_row"].to_numpy() == g_matched["source_row"].to_numpy()).all()
        assert (cohort["match_code"].to_numpy() == g_matched["match_code"].to_numpy()).all()
        assert (cohort["y_success"].to_numpy() == g_matched["y_success"].to_numpy()).all()
        cohort["y_shot"] = g_matched["y_shot"].to_numpy().astype(int)
        tensors = {}
        for cut in use_cuts:
            with np.load(P_REF / f"data_{cut}.npz", allow_pickle=False) as z:
                tensors[cut] = z["sequence"]
    else:
        cohort = g_cohort.copy()
        cohort["y_shot"] = cohort["y_shot"].to_numpy().astype(int)
        tensors = {cut: rep.load_view(cut, "sequence_tensor", G_SRC) for cut in use_cuts}
    for cut in use_cuts:
        assert tensors[cut].shape == (len(cohort), 14, 66), (front, cut, tensors[cut].shape)
    assert set(np.unique(cohort["y_success"])).issubset({0, 1})
    assert set(np.unique(cohort["y_shot"])).issubset({0, 1})
    return cohort, tensors


# ------------------------------------------------------------------------- braços
def ball_valid(seq: np.ndarray) -> np.ndarray:
    return seq[:, :, 32:34].astype(bool).all(axis=2)


def anchor_and_next(seq: np.ndarray):
    post = ball_valid(seq)[:, K0:]
    rows = np.arange(len(seq))
    first = post.argmax(axis=1)
    rest = post.copy()
    rest[rows, first] = False
    second = rest.argmax(axis=1)
    return post, first, second, post.sum(axis=1) >= 2


def direction_only(seq: np.ndarray, v0: float = V0) -> np.ndarray:
    out = seq.copy()
    post, first, second, use = anchor_and_next(seq)
    rows = np.arange(len(seq))
    anchor = seq[rows, K0 + first, :2]
    step = seq[rows, K0 + second, :2] - anchor
    norm = np.linalg.norm(step, axis=1)
    use = use & (norm > TOL)
    unit = np.zeros_like(step)
    unit[use] = step[use] / norm[use, None]
    t_anchor = seq[rows, K0 + first, 64]
    for j in range(seq.shape[1] - K0):
        change = use & post[:, j] & (j > first)
        elapsed = seq[change, K0 + j, 64] - t_anchor[change]
        out[change, K0 + j, :2] = anchor[change] + unit[change] * v0 * elapsed[:, None]
    return out


def direction_only_loop(seq: np.ndarray, v0: float = V0) -> np.ndarray:
    out = seq.copy()
    for i in range(len(seq)):
        slots = [k for k in range(K0, seq.shape[1]) if seq[i, k, 32] and seq[i, k, 33]]
        if len(slots) < 2:
            continue
        origin = seq[i, slots[0], :2]
        step = seq[i, slots[1], :2] - origin
        length = float(np.hypot(step[0], step[1]))
        if length <= TOL:
            continue
        for k in slots[1:]:
            out[i, k, :2] = origin + step / length * v0 * (seq[i, k, 64] - seq[i, slots[0], 64])
    return out


def retime(out: np.ndarray, seq: np.ndarray) -> np.ndarray:
    bm = out[:, :, 32:34].astype(bool).any(axis=2)
    fm = out[:, :, 34:64].astype(bool).any(axis=2)
    out[:, :, 64] = np.where(bm | fm, seq[:, :, 64], 0.0)
    out[:, :, 65] = np.where(fm, seq[:, :, 65], 0.0)
    return out


def arm_tensor(seq: np.ndarray, arm: str) -> np.ndarray:
    if arm == "ref":
        return seq.copy()
    if arm in PART_A_ALLOWED:
        allowed_val = set(PART_A_ALLOWED[arm])
        blocked_val = [c for c in range(32) if c not in allowed_val]
        blocked_all = blocked_val + [c + 32 for c in blocked_val]
        out = seq.copy()
        for ch in blocked_all:
            out[:, POST, ch] = 0.0
        return retime(out, seq)
    if arm in ("line_dir", "line_xy"):
        out = direction_only(seq) if arm == "line_dir" else seq.copy()
        for ch in AROUND_CH:
            out[:, POST, ch] = 0.0
        return retime(out, seq)
    raise ValueError(f"Braço desconhecido: {arm}")


def view_matrix(seq: np.ndarray, arm: str, view: str):
    rep = frozen("runner").rep
    armed = arm_tensor(seq, arm)
    if view == "sequence_tabular":
        return rep.as_tabular(armed), None
    if view == "D":
        return frozen("views").compact_D(armed)
    raise ValueError(f"Vista desconhecida: {view}")


# ------------------------------------------------------------------- conferências
def construction_checks(front: str, cohort: pd.DataFrame, tensors: dict) -> dict:
    rng = np.random.default_rng(20261128)
    out: dict = {}

    # 1. Alinhamento e taxas de y_shot / y_success
    if front == "P":
        train_m = cohort["outer_fold"].to_numpy() != 0
        test_m = cohort["outer_fold"].to_numpy() == 0
        out["target_summary"] = {
            "n_total": int(len(cohort)),
            "n_train": int(train_m.sum()),
            "n_test": int(test_m.sum()),
            "y_success_rate_train": float(cohort.loc[train_m, "y_success"].mean()),
            "y_success_rate_test": float(cohort.loc[test_m, "y_success"].mean()),
            "y_shot_rate_train": float(cohort.loc[train_m, "y_shot"].mean()),
            "y_shot_rate_test": float(cohort.loc[test_m, "y_shot"].mean()),
            "y_shot_count_test": int(cohort.loc[test_m, "y_shot"].sum()),
            "bank_row_link_verified": True,
        }
    else:
        out["target_summary"] = {
            "n_total": int(len(cohort)),
            "y_success_rate": float(cohort["y_success"].mean()),
            "y_shot_rate": float(cohort["y_shot"].mean()),
            "y_shot_count": int(cohort["y_shot"].sum()),
            "y_shot_when_y_success_0": int(cohort.loc[cohort["y_success"] == 0, "y_shot"].sum()),
            "y_shot_when_y_success_1": int(cohort.loc[cohort["y_success"] == 1, "y_shot"].sum()),
        }

    # 2. Testes de perturbação da Parte A em p0p6 (todos os 5 sub-braços)
    seq6 = tensors["p0p6"]
    part_a_checks = {}
    for arm in PART_A_SUBARMS:
        allowed_val = sorted(PART_A_ALLOWED[arm])
        blocked_val = [c for c in range(32) if c not in allowed_val]
        base = arm_tensor(seq6, arm)
        base_tab, _ = view_matrix(seq6, arm, "sequence_tabular")
        base_d, base_d_obs = view_matrix(seq6, arm, "D")

        # k <= 0 idêntico ao ref
        k_le_0_diff = float(np.abs(base[:, ~POST, :] - seq6[:, ~POST, :]).max())

        # Perturbação de TODOS os canais bloqueados em k > 0 (valores e máscaras)
        shaken_blocked = seq6.copy()
        for c in blocked_val:
            shaken_blocked[:, POST, c] = rng.normal(5e3, 1e3, shaken_blocked[:, POST, c].shape)
            shaken_blocked[:, POST, c + 32] = 1.0
        shaken_base = arm_tensor(shaken_blocked, arm)
        shaken_tab, _ = view_matrix(shaken_blocked, arm, "sequence_tabular")
        shaken_d, shaken_d_obs = view_matrix(shaken_blocked, arm, "D")

        diff_tensor = float(np.abs(shaken_base - base).max())
        diff_tab = float(np.abs(shaken_tab - base_tab).max())
        diff_d = float(np.abs(shaken_d - base_d).max())
        diff_d_obs = int(np.logical_xor(shaken_d_obs, base_d_obs).sum())

        # Controle positivo: perturbar os canais liberados em k > 0 deve mudar
        shaken_allowed = seq6.copy()
        for c in allowed_val:
            mask_c = seq6[:, POST, c + 32].astype(bool)
            noise = rng.normal(5e3, 1e3, shaken_allowed[:, POST, c].shape)
            shaken_allowed[:, POST, c] = np.where(mask_c, noise, shaken_allowed[:, POST, c])
        pos_diff = float(np.abs(arm_tensor(shaken_allowed, arm) - base).max())

        passed_arm = (
            k_le_0_diff == 0.0
            and diff_tensor == 0.0
            and diff_tab == 0.0
            and diff_d == 0.0
            and diff_d_obs == 0
            and pos_diff > 1.0
        )
        part_a_checks[arm] = {
            "allowed_value_channels": allowed_val,
            "allowed_mask_channels": [c + 32 for c in allowed_val],
            "k_le_0_max_abs_diff": k_le_0_diff,
            "blocked_perturbation_tensor_max_abs_diff": diff_tensor,
            "blocked_perturbation_seq_tab_max_abs_diff": diff_tab,
            "blocked_perturbation_D_max_abs_diff": diff_d,
            "blocked_perturbation_D_obs_mismatch": diff_d_obs,
            "positive_control_allowed_perturbation_max_abs_diff": pos_diff,
            "passed": bool(passed_arm),
        }
    out["part_a_perturbation_p0p6"] = part_a_checks

    # 3. Testes de construção da Parte B (line_dir, line_xy, strike_frozen) em p0p2 e p0p6
    part_b_checks = {}
    for cut in ("p0p2", "p0p6"):
        if cut not in tensors:
            continue
        seq = tensors[cut]
        fast = direction_only(seq)
        post, first, second, use = anchor_and_next(seq)
        rows = np.arange(len(seq))
        anchor = seq[rows, K0 + first, :2]
        t_anchor = seq[rows, K0 + first, 64]
        step = seq[rows, K0 + second, :2] - anchor
        norm = np.linalg.norm(step, axis=1)
        factor = rng.uniform(0.3, 3.0, len(seq))
        scaled = seq.copy()
        for j in range(seq.shape[1] - K0):
            change = use & post[:, j] & (j > first)
            scaled[change, K0 + j, :2] = anchor[change] + (seq[change, K0 + j, :2] - anchor[change]) * factor[change, None]
        speed_err, cross_err = 0.0, 0.0
        for j in range(seq.shape[1] - K0):
            change = use & (norm > TOL) & post[:, j] & (j > first)
            if not change.any():
                continue
            delta = fast[change, K0 + j, :2] - anchor[change]
            elapsed = seq[change, K0 + j, 64] - t_anchor[change]
            unit = step[change] / norm[change, None]
            speed_err = max(speed_err, float(np.abs(np.linalg.norm(delta, axis=1) / elapsed - V0).max()))
            cross_err = max(cross_err, float(np.abs(delta[:, 0] * unit[:, 1] - delta[:, 1] * unit[:, 0]).max()))
            assert ((delta * unit).sum(axis=1) > 0).all()
        shaken = seq.copy()
        for channel in [0, 1] + AROUND_CH[:5]:
            shaken[:, POST, channel] = rng.normal(5e3, 1e3, shaken[:, POST, channel].shape)
        part_b_checks[cut] = {
            "rows": int(len(seq)),
            "rows_changed": int((use & (norm > TOL)).sum()),
            "speed_invariance_max_abs_diff": float(np.abs(direction_only(scaled) - fast).max()),
            "speed_invariance_input_max_change_m": float(np.abs(scaled - seq).max()),
            "two_routes_max_abs_diff": float(np.abs(direction_only_loop(seq) - fast).max()),
            "speed_minus_v0_max_abs": speed_err,
            "off_direction_max_abs_m": cross_err,
            "other_channels_max_abs_diff": float(np.abs(np.delete(fast, [0, 1], axis=2) - np.delete(seq, [0, 1], axis=2)).max()),
            "strike_frozen_unchanged_by_post_perturbation": bool(np.array_equal(arm_tensor(shaken, "strike_frozen"), arm_tensor(seq, "strike_frozen"))),
            "positive_control_ref_changes": bool(not np.array_equal(shaken, seq)),
        }
    out["part_b_construction"] = part_b_checks

    # 4. Todos os braços idênticos em p0p0
    all_arms = ["ref"] + PART_A_SUBARMS + ["line_dir", "line_xy"]
    ref_p0p0 = arm_tensor(tensors["p0p0"], "ref")
    out["all_arms_identical_at_p0p0"] = bool(
        all(np.array_equal(arm_tensor(tensors["p0p0"], arm), ref_p0p0) for arm in all_arms)
    )

    out["passed"] = bool(
        all(v["passed"] for v in part_a_checks.values())
        and all(
            part_b_checks[cut][k] <= TOL
            for cut in part_b_checks
            for k in ("speed_invariance_max_abs_diff", "two_routes_max_abs_diff", "speed_minus_v0_max_abs", "off_direction_max_abs_m")
        )
        and all(
            part_b_checks[cut]["other_channels_max_abs_diff"] == 0.0
            and part_b_checks[cut]["speed_invariance_input_max_change_m"] > 1.0
            and part_b_checks[cut]["strike_frozen_unchanged_by_post_perturbation"]
            and part_b_checks[cut]["positive_control_ref_changes"]
            for cut in part_b_checks
        )
        and out["all_arms_identical_at_p0p0"]
    )
    return out


def plan() -> None:
    if (OUT / "plan.json").exists():
        raise SystemExit("plan.json já existe; este run não é replanejado.")
    hashes = {name: sha256(path) for name, path in FROZEN.items()}
    assert hashes["pl_representation"] == hashes["g_representation"] == sha256(TAB_REF / "representation.py") == sha256(TC_REF / "representation.py")
    p_cfg = json.loads((P_REF / "config.json").read_text())["proposed_experiment"]
    g_cfg = json.loads((G_REF / "config.json").read_text())["proposed_experiment"]
    assert p_cfg["logreg_candidates"] == g_cfg["logreg_candidates"]
    assert json.loads((TAB_REF / "config.json").read_text())["estimator"] == json.loads((TC_REF / "config.json").read_text())["estimator"]

    checks: dict = {}
    cells: list[dict] = []

    # Carregar ambas as frentes para conferir também alinhamento de tensor P vs G[bank_row]
    p_cohort, p_tensors = load_front("P", ["p0p0", "p0p2", "p0p6"])
    g_cohort, g_tensors = load_front("G", ["p0p0", "p0p2", "p0p6"])
    bank_rows = p_cohort["bank_row"].to_numpy()
    tensor_link_ok = {}
    for cut in ("p0p0", "p0p2", "p0p6"):
        diff = float(np.abs(p_tensors[cut] - g_tensors[cut][bank_rows]).max())
        tensor_link_ok[cut] = diff
        assert diff == 0.0, f"Mismatch de tensor P vs G[bank_row] em {cut}: {diff}"

    loaded = {"P": (p_cohort, p_tensors), "G": (g_cohort, g_tensors)}
    for front in ("P", "G"):
        cohort, tensors = loaded[front]
        checks[front] = construction_checks(front, cohort, tensors)
        if front == "P":
            checks[front]["tensor_vs_g_bank_row_max_abs_diff"] = tensor_link_ok
        print(
            front,
            json.dumps(
                {
                    "passed": checks[front]["passed"],
                    "all_arms_identical_at_p0p0": checks[front]["all_arms_identical_at_p0p0"],
                    "part_a_all_passed": all(v["passed"] for v in checks[front]["part_a_perturbation_p0p6"].values()),
                }
            ),
            flush=True,
        )

    dump(OUT / "construction_checks.json", checks)
    if not all(c["passed"] for c in checks.values()):
        raise SystemExit("Conferências de construção / perturbação reprovadas; nenhum ajuste é feito.")

    # Montagem ordenada das células: P (Parte A, depois Parte B), depois G (Parte A, depois Parte B)
    # Dentro da Parte A em p0p6, coloca strike_frozen e ref primeiro para validação imediata de replicação.
    schedule = [
        ("P", "A", "y_success", "p0p0", ["ref"]),
        ("P", "A", "y_success", "p0p6", ["strike_frozen", "ref", "post_attack_only", "post_defense_only", "post_pitch_control_only", "post_attack_and_defense"]),
        ("P", "B", "y_shot", "p0p0", PART_B_ARMS),
        ("P", "B", "y_shot", "p0p2", PART_B_ARMS),
        ("P", "B", "y_shot", "p0p6", PART_B_ARMS),
        ("G", "A", "y_success", "p0p0", ["ref"]),
        ("G", "A", "y_success", "p0p6", ["strike_frozen", "ref", "post_attack_only", "post_defense_only", "post_pitch_control_only", "post_attack_and_defense"]),
        ("G", "B", "y_shot", "p0p0", PART_B_ARMS),
        ("G", "B", "y_shot", "p0p6", PART_B_ARMS),
    ]

    for front, part, target, cut, arms in schedule:
        _, tensors = loaded[front]
        seen: dict[str, str] = {}
        for arm in arms:
            armed = arm_tensor(tensors[cut], arm)
            digest = array_hash(armed)
            source = seen.setdefault(digest, arm)
            if source != arm:
                for view in ("sequence_tabular", "D"):
                    assert np.array_equal(
                        view_matrix(tensors[cut], arm, view)[0],
                        view_matrix(tensors[cut], source, view)[0],
                    ), (front, part, cut, arm, view)
            for est in ESTIMATORS:
                cells.append(
                    {
                        "part": part,
                        "target": target,
                        "front": front,
                        "cut": cut,
                        "arm": arm,
                        "fit_arm": source,
                        "family": est["family"],
                        "view": est["view"],
                        "device": est["device"],
                        "tensor_sha256": digest,
                        "key": f"{part}__{target}__{front}__{cut}__{source}__{est['family']}__{est['view']}",
                    }
                )

    fit_keys = []
    for c in cells:
        if c["key"] not in fit_keys:
            fit_keys.append(c["key"])

    dump(
        OUT / "plan.json",
        {
            "addendum_sha256": sha256(ADDENDUM),
            "v0_m_per_s": V0,
            "frozen_sha256": hashes,
            "script_sha256": sha256(Path(__file__)),
            "part_a_allowed_channels": PART_A_ALLOWED,
            "cells": cells,
            "fit_keys": fit_keys,
            "candidates": {"lr": g_cfg["logreg_candidates"]},
        },
    )
    n_cpu = len({c["key"] for c in cells if c["device"] == "cpu"})
    n_gpu = len({c["key"] for c in cells if c["device"] == "gpu"})
    print(f"células totais: {len(cells)} | fits únicos: {len(fit_keys)} (cpu={n_cpu}, gpu={n_gpu})", flush=True)


# ------------------------------------------------------------------------ ajustes
class Clock:
    def __init__(self):
        path = OUT / "started_unix.txt"
        if not path.exists():
            with contextlib.suppress(FileExistsError):
                with open(path, "x") as stream:
                    stream.write(repr(time.time()))
        self.started = float(path.read_text())

    def check(self):
        if time.time() - self.started > 6 * 3600:
            raise TimeoutError("Teto de parede de 6 horas atingido")


def lr_cell(front: str, target: str, view: str, cohort: pd.DataFrame, x: np.ndarray, candidates: list[dict], clock: Clock) -> dict:
    """Seleção de C, OOF interna, calibração sigmoide e ajuste externo — estritamente no `target`."""
    runner = frozen("runner")
    y = cohort[target].to_numpy().astype(int)
    frames, records, fits = [], [], 0

    def fit(outer, seed, phase, j, candidate, train, predict):
        nonlocal fits
        clock.check()
        assert not set(train) & set(predict)
        assert not set(cohort.iloc[train].match_code) & set(cohort.iloc[predict].match_code)
        scaler = runner.ObservedScaler(view).fit(x[train])
        xt, xp = scaler.transform(x[train]), scaler.transform(x[predict])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter("always")
            model = LogisticRegression(**candidates[candidate], random_state=42).fit(xt, y[train])
            pr = model.predict_proba(xp)[:, 1]
            assert int(model.n_iter_.max()) < candidates[candidate]["max_iter"]
        assert not any(issubclass(w.category, ConvergenceWarning) for w in caught), (front, target, outer, phase, j)
        pr = np.asarray(pr, float)
        assert np.isfinite(pr).all() and np.all((pr >= 0) & (pr <= 1))
        fits += 1
        return pr

    for outer in range(FRONTS[front]):
        fold = cohort.outer_fold.to_numpy()
        train_ext, test = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        rotations = []
        for j in range(3):
            tr, va, _ = runner.rotation(cohort, outer, j)
            losses = []
            for candidate in range(len(candidates)):
                pr = fit(outer, 42, "select", j, candidate, tr, va)
                losses.append(float(log_loss(y[va], pr, labels=[0, 1])))
            chosen = runner.choose(losses)
            rotations.append({"rotation": j, "candidate": chosen, "losses": losses})
        mean_losses = np.mean([r["losses"] for r in rotations], axis=0)
        external = runner.choose(mean_losses)
        internal = np.full(len(cohort), np.nan)
        for j in range(3):
            tr, va, ca = runner.rotation(cohort, outer, j)
            internal[ca] = fit(outer, 42, "cal", j, rotations[j]["candidate"], np.sort(np.r_[tr, va]), ca)
        assert np.isfinite(internal[train_ext]).all() and np.isnan(internal[test]).all()
        calibrator, info = runner.calibrate(internal[train_ext], y[train_ext])
        assert info["converged"], (front, target, outer)
        raw = fit(outer, 42, "external", 3, external, train_ext, test)
        frames.append(
            pd.DataFrame(
                {
                    "source_row": cohort.source_row.to_numpy()[test],
                    "outer_fold": outer,
                    "seed": 42,
                    "p_raw": raw,
                    "p_calibrated": runner.apply_cal(calibrator, raw),
                }
            )
        )
        records.append(
            {
                "outer": outer,
                "seed": 42,
                "rotations": rotations,
                "external_candidate": external,
                "external_mean_losses": mean_losses.tolist(),
                "slope": info["slope"],
                "intercept": info["intercept"],
                "oof_sha256": array_hash(internal[train_ext]),
            }
        )
    return {"predictions": pd.concat(frames, ignore_index=True), "records": records, "fits": fits}


def tabicl_cell(front: str, target: str, view: str, cohort: pd.DataFrame, x: np.ndarray, observed: np.ndarray, clock: Clock) -> dict:
    """OOF interna, calibração sigmoide e contexto externo no TabICLv2 — estritamente no `target`."""
    import torch
    from tabicl import TabICLClassifier

    tc = frozen("tabicl")
    cfg = json.loads((TAB_REF / "config.json").read_text())
    assert cfg["estimator"] == tc.CFG["estimator"] and cfg["calibration"] == tc.CFG["calibration"]
    y = cohort[target].to_numpy().astype(int)
    offload = OUT / "runtime" / "offload" / f"pid{os.getpid()}"
    offload.mkdir(parents=True, exist_ok=True)
    frames, records, contexts, peak = [], [], 0, 0

    def context(train, query):
        nonlocal contexts, peak
        clock.check()
        assert not set(train) & set(query)
        assert not set(cohort.iloc[train].match_code) & set(cohort.iloc[query].match_code)
        scaler = tc.ObservedScaler("D").fit(x[train], observed[train])
        a = scaler.transform(x[train], observed[train])
        b = scaler.transform(x[query], observed[query])
        model = None
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42)
            model = TabICLClassifier(
                **cfg["estimator"],
                checkpoint_version=cfg["checkpoint"],
                model_path=TAB_REF / "runtime" / cfg["checkpoint"],
                disk_offload_dir=str(offload),
            )
            model.fit(a, y[train])
            assert np.array_equal(model.classes_, [0, 1])
            step = cfg["query_batch_size"]
            p = np.concatenate([model.predict_proba(b[i : i + step])[:, 1] for i in range(0, len(query), step)]).astype(float)
            peak = max(peak, int(torch.cuda.max_memory_reserved()))
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        contexts += 1
        return p

    for outer in range(FRONTS[front]):
        fold = cohort.outer_fold.to_numpy()
        train, test = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        inner = cohort[f"inner_for_outer_{outer}"].to_numpy()
        oof = np.full(len(cohort), np.nan)
        for k in range(3):
            oof[train[inner[train] == k]] = context(train[inner[train] != k], train[inner[train] == k])
        assert np.isfinite(oof[train]).all() and np.isnan(oof[test]).all()
        info = tc.calibrate(oof[train], y[train])
        assert info["converged"], (front, target, view, outer)
        raw = context(train, test)
        frames.append(
            pd.DataFrame(
                {
                    "source_row": cohort.source_row.to_numpy()[test],
                    "outer_fold": outer,
                    "seed": 42,
                    "p_raw": raw,
                    "p_calibrated": tc.apply_cal(raw, info),
                }
            )
        )
        records.append(
            {
                "outer": outer,
                "seed": 42,
                "slope": info["slope"],
                "intercept": info["intercept"],
                "oof_sha256": array_hash(oof[train]),
            }
        )
    return {
        "predictions": pd.concat(frames, ignore_index=True),
        "records": records,
        "fits": contexts,
        "peak_cuda_reserved_bytes": peak,
    }


def work(families: list[str], fronts: list[str], parts: list[str], limit: int | None) -> None:
    spec = json.loads((OUT / "plan.json").read_text())
    assert spec["addendum_sha256"] == sha256(ADDENDUM) and spec["script_sha256"] == sha256(Path(__file__))
    for name, path in FROZEN.items():
        assert spec["frozen_sha256"][name] == sha256(path), name

    todo: list[dict] = []
    seen_keys: set[str] = set()
    for cell in spec["cells"]:
        if (
            cell["family"] in families
            and cell["front"] in fronts
            and cell["part"] in parts
            and cell["arm"] == cell["fit_arm"]
            and cell["key"] not in seen_keys
        ):
            seen_keys.add(cell["key"])
            todo.append(cell)

    use_gpu = "tabicl" in families
    assert not ("tabicl" in families and "lr" in families), "Rode LR (CPU) e TabICL (GPU) em processos separados."
    clock = Clock()
    out_dir = OUT / "cells"
    out_dir.mkdir(exist_ok=True)
    data: dict = {}
    done = 0

    with contextlib.ExitStack() as stack:
        if use_gpu:
            LOCK.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(LOCK.open("a+"))
            # Lock exclusivo: garante no máximo 1 processo TabICLv2 por vez na H100
            fcntl.flock(handle, fcntl.LOCK_EX)
            stack.callback(fcntl.flock, handle, fcntl.LOCK_UN)
            import torch

            torch.set_num_threads(2)
            torch.set_num_interop_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        for cell in todo:
            if limit is not None and done >= limit:
                break
            key = cell["key"]
            target_file = out_dir / f"{key}.parquet"
            claim = out_dir / f"{key}.claim"
            if target_file.exists():
                continue
            try:
                with open(claim, "x") as stream:
                    stream.write(f"{os.uname().nodename} {os.getpid()} {time.time()}\n")
            except FileExistsError:
                continue

            try:
                front, cut = cell["front"], cell["cut"]
                if front not in data:
                    data.clear()
                    data[front] = load_front(front, ["p0p0", "p0p2", "p0p6"])
                cohort, tensors = data[front]
                x, observed = view_matrix(tensors[cut], cell["arm"], cell["view"])
                assert array_hash(arm_tensor(tensors[cut], cell["arm"])) == cell["tensor_sha256"]
                started = time.monotonic()
                if cell["family"] == "tabicl":
                    result = tabicl_cell(front, cell["target"], cell["view"], cohort, x, observed, clock)
                else:
                    result = lr_cell(front, cell["target"], cell["view"], cohort, x, spec["candidates"]["lr"], clock)
                frame = result.pop("predictions")
                for col in ("part", "target", "front", "cut", "family", "view", "fit_arm"):
                    frame[col] = cell[col]
                tmp = target_file.with_name(target_file.name + ".tmp")
                frame.to_parquet(tmp, index=False)
                tmp.replace(target_file)
                result.update(
                    key=key,
                    part=cell["part"],
                    target=cell["target"],
                    front=cell["front"],
                    cut=cell["cut"],
                    fit_arm=cell["fit_arm"],
                    family=cell["family"],
                    view=cell["view"],
                    device=cell["device"],
                    seconds=time.monotonic() - started,
                    n_features=int(x.shape[1]),
                    x_sha256=array_hash(x),
                    predictions_sha256=sha256(target_file),
                    host=os.uname().nodename,
                    pid=os.getpid(),
                )
                dump(out_dir / f"{key}.json", result)
                done += 1
                extra_msg = {}
                if "peak_cuda_reserved_bytes" in result:
                    extra_msg["peak_GiB"] = round(result["peak_cuda_reserved_bytes"] / (1 << 30), 2)
                print(
                    json.dumps({"cell": key, "seconds": round(result["seconds"], 1), "fits": result["fits"], **extra_msg}),
                    flush=True,
                )
            finally:
                if claim.exists():
                    claim.unlink()

    print("concluído neste processo:", done, flush=True)


def collect() -> None:
    spec = json.loads((OUT / "plan.json").read_text())
    missing = [key for key in spec["fit_keys"] if not (OUT / "cells" / f"{key}.parquet").exists()]
    frames = []
    for cell in spec["cells"]:
        path = OUT / "cells" / f"{cell['key']}.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame["arm"] = cell["arm"]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(OUT / "predictions.parquet", index=False)
    info = [json.loads(p.read_text()) for p in sorted((OUT / "cells").glob("*.json"))]
    pd.DataFrame([{k: v for k, v in i.items() if k != "records"} for i in info]).to_csv(OUT / "cells.csv", index=False)
    gpu_seconds = float(sum(i["seconds"] for i in info if i.get("device") == "gpu"))
    cpu_seconds = float(sum(i["seconds"] for i in info if i.get("device") == "cpu"))
    peak_gpu_bytes = int(max((i.get("peak_cuda_reserved_bytes", 0) for i in info), default=0))
    dump(
        OUT / "coverage.json",
        {
            "fit_keys": len(spec["fit_keys"]),
            "completed": len(spec["fit_keys"]) - len(missing),
            "missing": missing,
            "rows": int(len(table)),
            "fits": int(sum(i["fits"] for i in info)),
            "cpu_seconds_sum": cpu_seconds,
            "gpu_seconds_sum": gpu_seconds,
            "seconds_sum": cpu_seconds + gpu_seconds,
            "peak_cuda_reserved_bytes": peak_gpu_bytes,
            "peak_cuda_reserved_gib": peak_gpu_bytes / (1 << 30),
            "claims_left": sorted(p.name for p in (OUT / "cells").glob("*.claim")),
        },
    )
    print(f"faltando: {len(missing)} | linhas: {len(table)} | gpu_s: {gpu_seconds:.1f} | cpu_s: {cpu_seconds:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "work", "collect"])
    parser.add_argument("--families", default="lr")
    parser.add_argument("--fronts", default="P,G")
    parser.add_argument("--parts", default="A,B")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "work":
        work(args.families.split(","), args.fronts.split(","), args.parts.split(","), args.limit)
    else:
        collect()


if __name__ == "__main__":
    main()
