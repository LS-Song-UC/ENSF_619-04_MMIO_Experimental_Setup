"""Tables, figures and report for theatre-task records. Reuses the paired factorial analysis of mmio.analysis.

Conditions 1-16 are the factorial. Requests 17-19 are controls and appear only in their own comparisons.
One block is one item in one repeat. Repeats of an item are averaged first, so effects and their spread are over items.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mmio import analysis as base
from mmio.conditions import ALL_CONDITIONS, FLAG_NAMES

NUMERIC = ["block", "position", "group_size", "condition_id", *FLAG_NAMES, "elapsed_s", "gpu_Wh", "nvml_gpu_Wh",
           "combined_Wh", "listener_Wh", "qwen_Wh", "flux_Wh", "input_tokens", "text_tokens", "audio_duration_s",
           "auto_follows_stress", "auto_real_alternative"]
STAGES = ("listener_Wh", "qwen_Wh", "flux_Wh")
COMPARISONS = [  # (a, b, meaning of E[a] - E[b])
    (5, 17, "separate listener vs. Qwen hearing the clip itself, no photo"),
    (13, 18, "separate listener vs. Qwen hearing the clip itself, with photo"),
    (13, 19, "stress heard and scene seen vs. both given in writing"),
]


def load(root: Path, phase: str | None = None) -> pd.DataFrame:
    files = sorted(Path(root).rglob("trials.csv"))
    if not files:
        raise SystemExit(f"no trials.csv under {root}")
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    phases = sorted(df["phase"].unique())
    if phase is None and len(phases) > 1:
        raise SystemExit(f"several phases {phases}; choose one with --phase")
    phase = phase or phases[0]
    df = df[df["phase"] == phase].copy()
    if df.empty or df["attempt_id"].duplicated().any():
        raise SystemExit(f"no {phase} rows, or the same session appears twice under {root}")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    df["telemetry_valid"] = df["telemetry_valid"].str.lower().isin(["true", "1"])
    df["row_order"] = np.arange(len(df))
    df.attrs["phase"] = phase
    return df


def per_item(obs: pd.DataFrame) -> pd.DataFrame:
    """One row per request id and item: energy averaged over repeats, with the item number in `block`."""
    o = obs.groupby(["condition_id", "item"], as_index=False).agg({"E_Wh": "mean", "block": "min"})
    first = o.groupby("item")["block"].min().sort_values()
    return o.assign(block=o["item"].map({item: n for n, item in enumerate(first.index, 1)}))


def repeat_sd(o: pd.DataFrame) -> float:
    """Typical spread between repeats of the same item (pooled); blank without repeats."""
    g = o.groupby("item")["E_Wh"]
    df = (g.count() - 1).sum()
    return np.sqrt(((g.count() - 1) * g.var().fillna(0)).sum() / df) if df else np.nan


def pairs_right(o: pd.DataFrame) -> tuple:
    """(scenes with both stresses right, scenes with both stresses run). Same line and photo, so a fixed guess gets 0."""
    g = o.groupby("scene")["auto_answer"]
    full = o.groupby("scene")["stressed"].nunique() == 2
    return int((g.apply(lambda a: (a == "correct").all()) & full).sum()), int(full.sum())


def stress_pairs(o: pd.DataFrame) -> str:
    """Scenes where the stressed part changed for both stresses. Always changing the same part scores 0."""
    both = o.groupby("scene").filter(lambda g: g["stressed"].nunique() == 2)
    ok = both.groupby("scene")["auto_follows_stress"].apply(lambda s: bool((s == 1).all()))
    return f"{int(ok.sum())}/{len(ok)}"


def summarize(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, o in obs.groupby("condition_id"):
        got, full = pairs_right(o)
        e, a, g = o["E_Wh"], o["auto_answer"], o["group_size"]
        stages = o[list(STAGES)].div(g, axis=0)
        rows.append({
            "request_id": int(rid), "mode": o["mode"].iloc[0],
            "enabled": "+".join(f for f in FLAG_NAMES if o[f].iloc[0] == 1) or "typed only", "n": len(o), "group": int(g.iloc[0]),
            "mean_Wh": e.mean(),
            "sd_items_Wh": o.groupby("item")["E_Wh"].mean().std(), "sd_repeats_Wh": repeat_sd(o), "mean_s": (o["elapsed_s"] / g).mean(),
            **{s: stages[s].mean() for s in STAGES},
            "not_in_stages_Wh": (e - stages.sum(axis=1)).mean(),
            "nvml_over_cc": (o["nvml_gpu_Wh"] / o["gpu_Wh"]).mean(),
            "correct": int((a == "correct").sum()), "unknown": int((a == "unknown").sum()),
            "wrong": int((a == "wrong").sum()), "pairs_right": f"{got}/{full}",
            "follows_stress": int((o["auto_follows_stress"] == 1).sum()), "stress_pairs": stress_pairs(o),
            "real_alternative": int((o["auto_real_alternative"] == 1).sum()),
        })
    return pd.DataFrame(rows)


def compare_controls(obs: pd.DataFrame) -> pd.DataFrame:
    e = obs.set_index(["condition_id", "block"])["E_Wh"]
    ids, rows = set(obs["condition_id"]), []
    for a, b, meaning in COMPARISONS:
        if a in ids and b in ids:
            d = (e.loc[a] - e.loc[b]).dropna()
            rows.append({"comparison": f"E{a} - E{b}", "meaning": meaning, "mean_Wh": d.mean(), "sd_Wh": d.std(),
                         "min_Wh": d.min(), "max_Wh": d.max(), "n_items": len(d)})
    return pd.DataFrame(rows)


def run(root: Path, out: Path, phase: str | None = None) -> pd.DataFrame:
    import matplotlib.pyplot as plt
    df = load(root, phase)
    phase, obs = df.attrs["phase"], base.observations(df)
    if obs.empty:
        raise SystemExit("no completed request has a valid energy reading")
    items = per_item(obs)
    main = items[items["condition_id"] <= 16]
    out.mkdir(parents=True, exist_ok=True)
    summary, pairs = summarize(obs), base.paired_differences(main)
    tables = {"requests": summary, "controls": compare_controls(items)}
    base._style()
    figs = {}
    if set(main["condition_id"]) == {c.id for c in ALL_CONDITIONS}:
        figs["fig_conditions"] = base.fig_conditions(main, None, phase)
    if not pairs.empty:
        per_block, overall = base.factor_effects(pairs)
        cond = base.conditional_effects(pairs)
        tables |= {"factor_effects": overall, "conditional_effects": cond}
        pairs.to_csv(out / "paired_differences.csv", index=False)
        per_block.to_csv(out / "factor_effects_by_item.csv", index=False)
        if set(per_block["factor"]) == set(FLAG_NAMES):
            figs["fig_factor_effects"] = base.fig_factor_effects(per_block, overall, phase)
            figs["fig_conditional_effects"] = base.fig_conditional_effects(pairs, cond, phase)
    text = [f"# Theatre task: {phase}"]
    if phase != "formal":
        text.append(f"> **{phase.upper()} DATA, NOT RESULTS.** These items were used to develop the prompts.")
    text.append("Attempts: " + ", ".join(f"{k}={v}" for k, v in base.attempt_accounting(df).items()))
    text.append("Answer columns are an automatic first pass, not the final scores (see SCORING.md). "
                "Effects are averaged within each item first; blocks in the tables below are items.")
    for name, t in tables.items():
        if not t.empty:
            t.to_csv(out / f"{name}.csv", index=False)
            text.append(f"## {name.replace('_', ' ').capitalize()}\n\n" + base._md_table(t, {"mean_s": ".2f"}))
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        text.append(f"![{name}]({name}.png)")
    (out / "report.md").write_text("\n\n".join(text) + "\n")
    return summary
