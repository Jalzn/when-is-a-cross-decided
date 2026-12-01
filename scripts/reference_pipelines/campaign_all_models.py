#!/usr/bin/env python3
"""Adendo 03: os quatro braços da bola em todos os estimadores e nas duas frentes.

Etapas: `plan` (constrói braços, conferências de construção, lista de células),
`work` (ajusta células ainda não feitas; vários processos podem rodar juntos) e
`collect` (reúne as predições). A análise fica em `analyze.py`.

Importa, sem alterar, os módulos congelados das referências. Só grava nesta pasta.
"""
from __future__ import annotations

import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import shutil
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
ADDENDUM = ROOT / "experiments/15-temporal-models/BALLFREE_PROTOCOL_ADENDO03.md"
P_REF = RUNS / "20261101-pl-four-cut-01"
G_SRC = RUNS / "20261101-sequences-exploration-01"
G_REF = RUNS / "20261101-sequences-training-01"
TAB_REF = RUNS / "20261108-tabular-foundation-01"
TC_REF = RUNS / "20261108-tabicl-time-compact-01"
LOCK = ROOT / ".locks/ssac27-h100.lock"
OUT = Path(os.environ.get("BALL_ARMS_OUT", RUN))  # saídas; por padrão, esta pasta

V0 = 17.893885990262138  # m/s, adendo 02
K = np.arange(-10, 4)
K0 = int(np.flatnonzero(K == 0)[0])
POST = K > 0
AROUND_CH = [2, 3, 4, 5, 6, 34, 35, 36, 37, 38]  # cinco somas `around` e suas máscaras
BALL_CH = [0, 1, 32, 33]
TOL = 1e-9
CUTS = {"p0p0": 0.0, "p0p2": 0.2, "p0p6": 0.6}
ARMS = ["ref", "strike_frozen", "line_dir", "line_xy"]
FRONTS = {"P": 1, "G": 5}  # folds externos
FAMILIES = {
    "lr": {"views": ["sequence_tabular", "summary_matched"], "seeds": [42], "device": "cpu"},
    "xgb": {"views": ["sequence_tabular", "summary_matched"], "seeds": [42, 43, 44], "device": "cpu"},
    "tcn": {"views": ["sequence_tabular"], "seeds": [42, 43, 44], "device": "gpu"},
    "transformer": {"views": ["sequence_tabular"], "seeds": [42, 43, 44], "device": "gpu"},
    "tabicl": {"views": ["sequence_tabular", "summary_matched", "D"], "seeds": [42], "device": "gpu"},
}
FROZEN = {
    "pl_runner": P_REF / "runner.py", "pl_neural": P_REF / "neural.py", "pl_representation": P_REF / "representation.py",
    "pl_config": P_REF / "config.json", "pl_cohort": P_REF / "cohort.parquet",
    "pl_p0p0": P_REF / "data_p0p0.npz", "pl_p0p2": P_REF / "data_p0p2.npz", "pl_p0p6": P_REF / "data_p0p6.npz",
    "g_bank": G_SRC / "sequence_bank.npz", "g_cohort": G_SRC / "cohort.parquet", "g_config": G_SRC / "config.json",
    "g_representation": G_SRC / "representation.py", "g_train_config": G_REF / "config.json", "g_neural": G_REF / "neural.py",
    "tabicl_config": TAB_REF / "config.json", "tabicl_pipeline": TAB_REF / "pipeline.py",
    "tc_views": TC_REF / "views.py", "tc_pipeline": TC_REF / "pipeline.py", "tc_config": TC_REF / "config.json",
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
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=lambda a: a.item() if isinstance(a, np.generic) else str(a)) + "\n")
    tmp.replace(path)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_modules: dict = {}


def frozen(name: str):
    """Módulos congelados, carregados sob demanda. O runner fixa threads e lê só a própria config."""
    if name not in _modules:
        if name == "runner":
            sys.path.insert(0, str(P_REF))
            _modules[name] = load_module("frozen_pl_runner", P_REF / "runner.py")
        elif name == "neural":
            frozen("runner")
            _modules[name] = load_module("neural", P_REF / "neural.py")
        elif name == "views":
            _modules[name] = load_module("frozen_tc_views", TC_REF / "views.py")
        elif name == "tabicl":
            frozen("runner")
            sys.path.append(str(TC_REF))
            _modules[name] = load_module("frozen_tc_pipeline", TC_REF / "pipeline.py")
    return _modules[name]


# ----------------------------------------------------------------------- entradas
def load_front(front: str):
    rep = frozen("runner").rep
    if front == "P":
        cohort = pd.read_parquet(P_REF / "cohort.parquet")
        tensors = {}
        for cut in CUTS:
            with np.load(P_REF / f"data_{cut}.npz", allow_pickle=False) as z:
                tensors[cut] = z["sequence"]
    else:
        cohort = pd.read_parquet(G_SRC / "cohort.parquet")
        tensors = {cut: rep.load_view(cut, "sequence_tensor", G_SRC) for cut in CUTS}
    for cut in CUTS:
        assert tensors[cut].shape == (len(cohort), 14, 66), (front, cut, tensors[cut].shape)
    return cohort, tensors


# ------------------------------------------------------------------------- braços
def ball_valid(seq: np.ndarray) -> np.ndarray:
    return seq[:, :, 32:34].astype(bool).all(axis=2)


def anchor_and_next(seq: np.ndarray):
    """Primeiro e segundo slots com bola válida em k >= 0, por linha."""
    post = ball_valid(seq)[:, K0:]
    rows = np.arange(len(seq))
    first = post.argmax(axis=1)
    rest = post.copy()
    rest[rows, first] = False
    second = rest.argmax(axis=1)
    return post, first, second, post.sum(axis=1) >= 2


def direction_only(seq: np.ndarray, v0: float = V0) -> np.ndarray:
    """Bola pós-âncora na mesma direção da reta, com velocidade v0. Máscaras e tempos intactos."""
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
    """Segunda rota, linha a linha, escrita a partir do texto do adendo 02."""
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
    if arm == "strike_frozen":
        out = seq.copy()
        for channel in BALL_CH + AROUND_CH:
            out[:, POST, channel] = 0.0
        return retime(out, seq)
    out = direction_only(seq) if arm == "line_dir" else seq.copy()
    for channel in AROUND_CH:
        out[:, POST, channel] = 0.0
    return retime(out, seq)


def view_matrix(seq: np.ndarray, arm: str, view: str):
    """Devolve (X, observed); `observed` só existe na vista D."""
    rep = frozen("runner").rep
    armed = arm_tensor(seq, arm)
    if view == "sequence_tabular":
        return rep.as_tabular(armed), None
    if view == "D":
        return frozen("views").compact_D(armed)
    if arm == "ref":
        return rep.matched_summary(armed), None
    summary = rep.summary_from_sequence(armed)
    strike = seq.copy()
    strike[:, POST, :64] = 0.0
    summary[:, :5] = rep.summary_from_sequence(strike)[:, :5]  # retrato das somas em torno: regra do strike_frozen
    valid = np.isfinite(summary)
    return np.concatenate([np.where(valid, summary, 0.0), valid, rep.visibility_time(armed)], axis=1), None


# ------------------------------------------------------------------- conferências
def construction_checks(front: str, tensors: dict) -> dict:
    out = {}
    rng = np.random.default_rng(20261124)
    for cut in ("p0p2", "p0p6"):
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
        # perturbação de bola e around em k > 0 não muda o strike_frozen; muda o ref
        shaken = seq.copy()
        for channel in [0, 1] + AROUND_CH[:5]:
            shaken[:, POST, channel] = rng.normal(5e3, 1e3, shaken[:, POST, channel].shape)
        first_speed = use & ball_valid(seq)[:, K0] & ball_valid(seq)[:, K0 + 1]
        speed = np.linalg.norm(seq[first_speed, K0 + 1, :2] - seq[first_speed, K0, :2], axis=1) / (seq[first_speed, K0 + 1, 64] - seq[first_speed, K0, 64])
        out[cut] = {
            "rows": int(len(seq)), "rows_changed": int((use & (norm > TOL)).sum()), "rows_fewer_than_two_valid": int((~use).sum()),
            "speed_invariance_max_abs_diff": float(np.abs(direction_only(scaled) - fast).max()),
            "speed_invariance_input_max_change_m": float(np.abs(scaled - seq).max()),
            "two_routes_max_abs_diff": float(np.abs(direction_only_loop(seq) - fast).max()),
            "speed_minus_v0_max_abs": speed_err, "off_direction_max_abs_m": cross_err,
            "other_channels_max_abs_diff": float(np.abs(np.delete(fast, [0, 1], axis=2) - np.delete(seq, [0, 1], axis=2)).max()),
            "strike_frozen_unchanged_by_post_perturbation": bool(np.array_equal(arm_tensor(shaken, "strike_frozen"), arm_tensor(seq, "strike_frozen"))),
            "positive_control_ref_changes": bool(not np.array_equal(shaken, seq)),
            "median_first_segment_speed_m_per_s": float(np.median(speed)),
        }
    frozen_at_strike = arm_tensor(tensors["p0p0"], "strike_frozen")
    out["arms_identical_at_strike"] = bool(all(np.array_equal(arm_tensor(tensors["p0p0"], arm), frozen_at_strike) for arm in ARMS))
    out["passed"] = bool(
        all(out[cut][key] <= TOL for cut in ("p0p2", "p0p6") for key in
            ("speed_invariance_max_abs_diff", "two_routes_max_abs_diff", "speed_minus_v0_max_abs", "off_direction_max_abs_m"))
        and all(out[cut]["other_channels_max_abs_diff"] == 0 and out[cut]["speed_invariance_input_max_change_m"] > 1
                and out[cut]["strike_frozen_unchanged_by_post_perturbation"] and out[cut]["positive_control_ref_changes"] for cut in ("p0p2", "p0p6"))
        and out["arms_identical_at_strike"])
    return out


def plan() -> None:
    if (OUT / "plan.json").exists():
        raise SystemExit("plan.json já existe; este run não é replanejado.")
    hashes = {name: sha256(path) for name, path in FROZEN.items()}
    assert hashes["pl_representation"] == hashes["g_representation"] == sha256(TAB_REF / "representation.py") == sha256(TC_REF / "representation.py")
    p_cfg = json.loads((P_REF / "config.json").read_text())["proposed_experiment"]
    g_cfg = json.loads((G_REF / "config.json").read_text())["proposed_experiment"]
    assert p_cfg["logreg_candidates"] == g_cfg["logreg_candidates"] and p_cfg["neural_candidates"] == g_cfg["neural_candidates"]
    assert json.loads((TAB_REF / "config.json").read_text())["estimator"] == json.loads((TC_REF / "config.json").read_text())["estimator"]
    checks, cells = {}, []
    for front in FRONTS:
        cohort, tensors = load_front(front)
        checks[front] = construction_checks(front, tensors)
        for cut in CUTS:
            seen: dict = {}
            for arm in ARMS:
                digest = array_hash(arm_tensor(tensors[cut], arm))
                source = seen.setdefault(digest, arm)
                if source != arm:  # entradas idênticas: as três vistas também precisam coincidir
                    for view in ("sequence_tabular", "summary_matched", "D"):
                        assert np.array_equal(view_matrix(tensors[cut], arm, view)[0], view_matrix(tensors[cut], source, view)[0]), (front, cut, arm, view)
                for family, spec in FAMILIES.items():
                    for view in spec["views"]:
                        cells.append({"front": front, "cut": cut, "arm": arm, "family": family, "view": view, "tensor_sha256": digest,
                                      "fit_arm": source, "device": spec["device"],
                                      "key": f"{front}__{cut}__{source}__{family}__{view}"})
        print(front, json.dumps({k: v for k, v in checks[front].items() if k in ("passed", "arms_identical_at_strike")}), flush=True)
    dump(OUT / "construction_checks.json", checks)
    if not all(c["passed"] for c in checks.values()):
        raise SystemExit("Conferências de construção reprovadas; nenhum ajuste é feito.")
    dump(OUT / "plan.json", {"addendum_sha256": sha256(ADDENDUM), "v0_m_per_s": V0, "frozen_sha256": hashes,
                             "campaign_sha256": sha256(Path(__file__)), "cells": cells,
                             "fit_keys": sorted({c["key"] for c in cells}),
                             "candidates": {"lr": g_cfg["logreg_candidates"], "xgb": g_cfg["xgboost_candidates"], "neural": g_cfg["neural_candidates"]}})
    print("células:", len(cells), "ajustadas:", len({c["key"] for c in cells}))


# ------------------------------------------------------------------------ ajustes
class Clock:
    """Substitui o orçamento do runner: teto de parede de 12 h desde o primeiro ajuste do run."""

    def __init__(self):
        path = OUT / "started_unix.txt"
        if not path.exists():
            with contextlib.suppress(FileExistsError):
                with open(path, "x") as stream:
                    stream.write(repr(time.time()))
        self.started = float(path.read_text())

    def check(self):
        if time.time() - self.started > 12 * 3600:
            raise TimeoutError("Teto de 12 horas do adendo 03 atingido")

    def persist(self):
        pass


def classic_cell(front, cut, family, view, cohort, x, candidates, clock, scratch: Path) -> dict:
    """Seleção, OOF interna, calibração e ajuste externo, como `train_arm` dos runners congelados."""
    runner = frozen("runner")
    y = cohort.y_success.to_numpy()
    neural = family in ("tcn", "transformer")
    seeds = FAMILIES[family]["seeds"]
    cut_index = K0 + int(round(CUTS[cut] / 0.2))
    grid = candidates["neural" if neural else family]
    frames, records, fits = [], [], 0

    def fit(outer, seed, phase, j, candidate, train, predict, epochs=None):
        nonlocal fits
        clock.check()
        assert not set(train) & set(predict)
        assert not set(cohort.iloc[train].match_code) & set(cohort.iloc[predict].match_code)
        scaler = runner.ObservedScaler(view).fit(x[train])
        xt, xp = scaler.transform(x[train]), scaler.transform(x[predict])
        derived = runner.seed_for(seed, outer, {"select": 0, "cal": 1, "external": 2}[phase], j)
        extra = {}
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter("always")
            if family == "lr":
                model = LogisticRegression(**grid[candidate], random_state=42).fit(xt, y[train])
                pr = model.predict_proba(xp)[:, 1]
                assert int(model.n_iter_.max()) < grid[candidate]["max_iter"]
            elif family == "xgb":
                from xgboost import XGBClassifier
                model = XGBClassifier(**grid[candidate], tree_method="hist", device="cpu", n_jobs=2, random_state=derived,
                                      objective="binary:logistic", eval_metric="logloss", verbosity=0).fit(xt, y[train])
                pr = model.predict_proba(xp)[:, 1]
            else:
                work = scratch / f"o{outer}_s{seed}_{phase}{j}_c{candidate}"
                work.mkdir(parents=True, exist_ok=True)
                pr, extra = frozen("neural").train_network(family, xt, y[train], xp, y[predict] if phase == "select" else None,
                                                          grid[candidate], derived, epochs, work, clock, cut=cut_index)
                if phase == "external":
                    keep = OUT / "models" / scratch.name
                    keep.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(work / "model.pt", keep / f"o{outer}_s{seed}.pt")
                shutil.rmtree(work)
        assert not any(issubclass(w.category, ConvergenceWarning) for w in caught), (family, view, outer, phase, j)
        pr = np.asarray(pr, float)
        assert np.isfinite(pr).all() and np.all((pr >= 0) & (pr <= 1))
        fits += 1
        return pr, extra

    for outer in range(FRONTS[front]):
        fold = cohort.outer_fold.to_numpy()
        train_ext, test = np.flatnonzero(fold != outer), np.flatnonzero(fold == outer)
        rotations = []
        for j in range(3):
            tr, va, _ = runner.rotation(cohort, outer, j)
            losses, epochs = [], []
            for candidate in range(2):
                pr, extra = fit(outer, 42, "select", j, candidate, tr, va)
                losses.append(float(log_loss(y[va], pr, labels=[0, 1])))
                epochs.append(extra.get("best_epoch"))
            chosen = runner.choose(losses)
            rotations.append({"rotation": j, "candidate": chosen, "epochs": epochs[chosen] if neural else None, "losses": losses, "candidate_epochs": epochs})
        mean_losses = np.mean([r["losses"] for r in rotations], axis=0)
        external = runner.choose(mean_losses)
        external_epochs = int(np.median([r["candidate_epochs"][external] for r in rotations])) if neural else None
        for seed in seeds:
            internal = np.full(len(cohort), np.nan)
            for j in range(3):
                tr, va, ca = runner.rotation(cohort, outer, j)
                internal[ca], _ = fit(outer, seed, "cal", j, rotations[j]["candidate"], np.sort(np.r_[tr, va]), ca, epochs=rotations[j]["epochs"])
            assert np.isfinite(internal[train_ext]).all() and np.isnan(internal[test]).all()
            calibrator, info = runner.calibrate(internal[train_ext], y[train_ext])
            assert info["converged"], (family, view, outer, seed)
            raw, _ = fit(outer, seed, "external", 3, external, train_ext, test, epochs=external_epochs)
            frames.append(pd.DataFrame({"source_row": cohort.source_row.to_numpy()[test], "outer_fold": outer, "seed": seed,
                                        "p_raw": raw, "p_calibrated": runner.apply_cal(calibrator, raw)}))
            records.append({"outer": outer, "seed": seed, "rotations": rotations, "external_candidate": external,
                            "external_epochs": external_epochs, "external_mean_losses": mean_losses.tolist(),
                            "slope": info["slope"], "intercept": info["intercept"],
                            "oof_sha256": array_hash(internal[train_ext])})
    return {"predictions": pd.concat(frames, ignore_index=True), "records": records, "fits": fits}


def tabicl_cell(front, cut, view, cohort, x, observed, clock) -> dict:
    """OOF interna, calibração e contexto externo, como o pipeline congelado do TabICL."""
    import torch
    from tabicl import TabICLClassifier
    tc = frozen("tabicl")
    cfg = json.loads((TAB_REF / "config.json").read_text())
    assert cfg["estimator"] == tc.CFG["estimator"] and cfg["calibration"] == tc.CFG["calibration"]
    y = cohort.y_success.to_numpy()
    offload = OUT / "runtime" / "offload" / f"pid{os.getpid()}"
    offload.mkdir(parents=True, exist_ok=True)
    frames, records, contexts, peak = [], [], 0, 0

    def context(train, query):
        nonlocal contexts, peak
        clock.check()
        assert not set(train) & set(query)
        assert not set(cohort.iloc[train].match_code) & set(cohort.iloc[query].match_code)
        if view == "D":
            scaler = tc.ObservedScaler("D").fit(x[train], observed[train])
            a, b = scaler.transform(x[train], observed[train]), scaler.transform(x[query], observed[query])
        else:
            scaler = tc.ObservedScaler(view).fit(x[train])
            a, b = scaler.transform(x[train]), scaler.transform(x[query])
        model = None
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42)
            model = TabICLClassifier(**cfg["estimator"], checkpoint_version=cfg["checkpoint"],
                                     model_path=TAB_REF / "runtime" / cfg["checkpoint"], disk_offload_dir=str(offload))
            model.fit(a, y[train])
            assert np.array_equal(model.classes_, [0, 1])
            step = cfg["query_batch_size"]
            p = np.concatenate([model.predict_proba(b[i:i + step])[:, 1] for i in range(0, len(query), step)]).astype(float)
            peak = max(peak, int(torch.cuda.max_memory_reserved()))
        finally:
            del model
            import gc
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
        assert info["converged"], (view, outer)
        raw = context(train, test)
        frames.append(pd.DataFrame({"source_row": cohort.source_row.to_numpy()[test], "outer_fold": outer, "seed": 42,
                                    "p_raw": raw, "p_calibrated": tc.apply_cal(raw, info)}))
        records.append({"outer": outer, "seed": 42, "slope": info["slope"], "intercept": info["intercept"], "oof_sha256": array_hash(oof[train])})
    return {"predictions": pd.concat(frames, ignore_index=True), "records": records, "fits": contexts, "peak_cuda_reserved_bytes": peak}


def work(families: list[str], fronts: list[str], limit: int | None) -> None:
    spec = json.loads((OUT / "plan.json").read_text())
    assert spec["addendum_sha256"] == sha256(ADDENDUM) and spec["campaign_sha256"] == sha256(Path(__file__))
    for name, path in FROZEN.items():
        assert spec["frozen_sha256"][name] == sha256(path), name
    todo: dict = {}
    for cell in spec["cells"]:
        if cell["family"] in families and cell["front"] in fronts and cell["arm"] == cell["fit_arm"]:
            todo[cell["key"]] = cell
    gpu = any(FAMILIES[f]["device"] == "gpu" for f in families)
    assert not ("tabicl" in families and any(f in ("tcn", "transformer") for f in families)), "TabICL roda em processo separado das redes"
    clock = Clock()
    out_dir = OUT / "cells"
    out_dir.mkdir(exist_ok=True)
    data: dict = {}
    done = 0
    with contextlib.ExitStack() as stack:
        if gpu:
            LOCK.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(LOCK.open("a+"))
            fcntl.flock(handle, fcntl.LOCK_SH)  # compartilhado entre os processos deste run
            stack.callback(fcntl.flock, handle, fcntl.LOCK_UN)
            import torch
            if any(f in ("tcn", "transformer") for f in families):
                frozen("neural").configure_torch()
            else:
                torch.set_num_threads(2)
                torch.set_num_interop_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        for key, cell in todo.items():
            if limit is not None and done >= limit:
                break
            target = out_dir / f"{key}.parquet"
            claim = out_dir / f"{key}.claim"
            if target.exists():
                continue
            try:
                with open(claim, "x") as stream:
                    stream.write(f"{os.uname().nodename} {os.getpid()} {time.time()}\n")
            except FileExistsError:
                continue
            front, cut = cell["front"], cell["cut"]
            if front not in data:
                data.clear()
                data[front] = load_front(front)
            cohort, tensors = data[front]
            x, observed = view_matrix(tensors[cut], cell["arm"], cell["view"])
            assert array_hash(arm_tensor(tensors[cut], cell["arm"])) == cell["tensor_sha256"]
            started = time.monotonic()
            if cell["family"] == "tabicl":
                result = tabicl_cell(front, cut, cell["view"], cohort, x, observed, clock)
            else:
                scratch = OUT / "scratch" / key
                result = classic_cell(front, cut, cell["family"], cell["view"], cohort, x, spec["candidates"], clock, scratch)
            frame = result.pop("predictions")
            for name in ("front", "cut", "family", "view"):
                frame[name] = cell[name]
            frame["fit_arm"] = cell["fit_arm"]
            tmp = target.with_name(target.name + ".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(target)
            result.update(key=key, seconds=time.monotonic() - started, n_features=int(x.shape[1]), x_sha256=array_hash(x),
                          predictions_sha256=sha256(target), host=os.uname().nodename, pid=os.getpid())
            dump(out_dir / f"{key}.json", result)
            claim.unlink()
            done += 1
            print(json.dumps({"cell": key, "seconds": round(result["seconds"], 1), "fits": result["fits"]}), flush=True)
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
    dump(OUT / "coverage.json", {"fit_keys": len(spec["fit_keys"]), "missing": missing, "rows": int(len(table)),
                                 "fits": int(sum(i["fits"] for i in info)), "seconds_sum": float(sum(i["seconds"] for i in info)),
                                 "claims_left": sorted(p.name for p in (OUT / "cells").glob("*.claim"))})
    print("faltando:", len(missing), "linhas:", len(table))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "work", "collect"])
    parser.add_argument("--families", default=",".join(FAMILIES))
    parser.add_argument("--fronts", default="P,G")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "work":
        work(args.families.split(","), args.fronts.split(","), args.limit)
    else:
        collect()


if __name__ == "__main__":
    main()
