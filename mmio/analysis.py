"""Analysis of trial records (paper §3.6). Needs pandas, numpy, matplotlib.

Observation unit: one completed slot. In formal data that is the first attempt
in a (block, position) slot with status=ok and a valid GPU reading; failed
attempts stay in the attempt counts. Energy per request is gpu_Wh / group_size.

Factor effect (per block): for each of the 8 pairs of conditions that differ only
in that factor, E(enabled) - E(disabled); the block effect is their mean. The
conditional table keeps the 8 pairs separate (averaged over blocks) to show
whether an increment depends on the accompanying modalities.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .conditions import ALL_CONDITIONS, FLAG_NAMES, Condition

SETS = ["T", "T+S", "T+I", "T+S+I"]
FACTOR_LABELS = {
    "speech_in": "Speech input",
    "image_in": "Image input",
    "speech_out": "Speech output",
    "image_out": "Image output",
}
ANCHORS = [  # (enabled, disabled, meaning) from §3.6
    (2, 1, "speak a written answer to a typed request"),
    (16, 14, "illustrate a written + spoken answer to a multimodal request"),
]
NUMERIC = [
    "block", "position", "group_size", "condition_id", *FLAG_NAMES, "elapsed_s", "gpu_Wh",
    "mean_gpu_W", "cpu_Wh", "ram_Wh", "combined_Wh", "nvml_gpu_Wh", "ab_scenario_gCO2e",
    "t_qwen_s", "t_janus_s", "peak_gpu_mem_GB", "input_tokens", "text_tokens",
    "audio_duration_s",
]


def in_set(c: Condition) -> str:
    return "T" + "+S" * c.speech_in + "+I" * c.image_in


def out_set(c: Condition) -> str:
    return "T" + "+S" * c.speech_out + "+I" * c.image_out


# ------------------------------------------------------------------- loading

def load_trials(root: Path, phase: str | None = None) -> pd.DataFrame:
    """Every trials.csv under root, restricted to one phase (never mixed)."""
    files = sorted(Path(root).rglob("trials.csv"))
    if not files:
        raise FileNotFoundError(f"no trials.csv under {root}")
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files],
                   ignore_index=True)
    phases = sorted(df["phase"].unique())
    if phase is None:
        if len(phases) != 1:
            raise ValueError(f"records contain several phases {phases}; choose one with --phase")
        phase = phases[0]
    df = df[df["phase"] == phase].copy()
    if df.empty:
        raise ValueError(f"no rows with phase={phase!r} (found {phases})")
    if df["attempt_id"].duplicated().any():
        raise ValueError("duplicate attempt_id values: the same session was found twice under root")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    df["group_size"] = df["group_size"].fillna(1)
    df["telemetry_valid"] = df["telemetry_valid"].str.lower().isin(["true", "1"])
    df["row_order"] = np.arange(len(df))
    df.attrs["phase"] = phase
    return df


def observations(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[(df["status"] == "ok") & df["telemetry_valid"]].copy()
    ok["E_Wh"] = ok["gpu_Wh"] / ok["group_size"]
    ok["E_combined_Wh"] = ok["combined_Wh"] / ok["group_size"]
    blocked = ok["block"].notna()
    first = (ok[blocked].sort_values("row_order")
             .drop_duplicates(["block", "position"], keep="first"))
    return pd.concat([first, ok[~blocked]]).sort_values("row_order")


# ----------------------------------------------------------------- summaries

def condition_summary(df: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for c in ALL_CONDITIONS:
        rows = df[df["condition_id"] == c.id]
        o = obs[obs["condition_id"] == c.id]
        blocked = rows["block"].notna()
        n_slots = (rows[blocked][["block", "position"]].drop_duplicates().shape[0]
                   + int((~blocked).sum()))
        e = o["E_Wh"]
        rec = {
            "condition_id": c.id, "input": in_set(c), "output": out_set(c),
            "attempts": len(rows), "slots": n_slots, "n_valid": len(o),
            "mean_Wh": e.mean(), "sd_Wh": e.std(ddof=1) if len(e) > 1 else np.nan,
            "min_Wh": e.min(), "max_Wh": e.max(),
            "mean_elapsed_s": o["elapsed_s"].mean(),
            "mean_gpu_W": (3600 * o["E_Wh"] / o["elapsed_s"]).mean(),
            "mean_text_tokens": o["text_tokens"].mean(),
            "mean_audio_s": o["audio_duration_s"].mean(),
            "mean_combined_Wh": o["E_combined_Wh"].mean(),
            "nvml_over_cc": (o["nvml_gpu_Wh"] / o["gpu_Wh"]).mean(),
        }
        rec["ab_gCO2e"] = rec["mean_combined_Wh"] / 1000 * cfg.AB_INTENSITY_G_PER_KWH
        rec["ab_sensitivity_gCO2e"] = (rec["mean_combined_Wh"] / 1000
                                       * cfg.AB_INTENSITY_SENSITIVITY_G_PER_KWH)
        for mod in ("text", "speech", "image", "overall"):
            v = o[f"verdict_{mod}"]
            rec[f"{mod}_pass"] = int((v == "pass").sum())
            rec[f"{mod}_pending"] = int((v == "pending").sum())
        # Successful responses per Wh (D23): failed responses add energy but no success.
        scored = len(o) > 0 and rec["overall_pending"] == 0
        rec["success_per_Wh"] = rec["overall_pass"] / e.sum() if scored else np.nan
        out.append(rec)
    return pd.DataFrame(out)


def paired_differences(obs: pd.DataFrame) -> pd.DataFrame:
    """All within-block pairs differing in exactly one factor: 4 x 8 per block."""
    b = obs[obs["block"].notna()]
    if b.empty:
        return pd.DataFrame(columns=["block", "factor", "on_id", "off_id", "context", "diff_Wh"])
    energy = b.set_index(["block", "condition_id"])["E_Wh"]
    rows = []
    for block in sorted(b["block"].unique()):
        for factor in FLAG_NAMES:
            for off in ALL_CONDITIONS:
                if getattr(off, factor):
                    continue
                on = dataclasses.replace(off, **{factor: True})
                e_on, e_off = energy.get((block, on.id)), energy.get((block, off.id))
                if e_on is None or e_off is None:
                    continue
                rows.append({
                    "block": int(block), "factor": factor, "on_id": on.id, "off_id": off.id,
                    "context": f"in {in_set(off)}, out {out_set(off)}",
                    "diff_Wh": e_on - e_off,
                })
    return pd.DataFrame(rows)


def factor_effects(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_block = (pairs.groupby(["factor", "block"])["diff_Wh"]
                 .agg(effect_Wh="mean", n_pairs="count").reset_index())
    overall = (per_block.groupby("factor")["effect_Wh"]
               .agg(mean_Wh="mean", sd_Wh="std", min_Wh="min", max_Wh="max", n_blocks="count")
               .reindex(FLAG_NAMES).reset_index())
    return per_block, overall


def conditional_effects(pairs: pd.DataFrame) -> pd.DataFrame:
    return (pairs.groupby(["factor", "off_id", "on_id", "context"], sort=False)["diff_Wh"]
            .agg(mean_Wh="mean", sd_Wh="std", min_Wh="min", max_Wh="max", n_blocks="count")
            .reset_index())


def anchors(pairs: pd.DataFrame) -> pd.DataFrame:
    out = []
    for on, off, meaning in ANCHORS:
        d = pairs[(pairs["on_id"] == on) & (pairs["off_id"] == off)]["diff_Wh"]
        out.append({"comparison": f"E{on} − E{off}", "meaning": meaning,
                    "mean_Wh": d.mean(), "min_Wh": d.min(), "max_Wh": d.max(), "n_blocks": len(d)})
    return pd.DataFrame(out)


def attempt_accounting(df: pd.DataFrame) -> dict:
    return {
        "attempts": len(df),
        "ok_valid": int(((df["status"] == "ok") & df["telemetry_valid"]).sum()),
        "ok_invalid_telemetry": int(((df["status"] == "ok") & ~df["telemetry_valid"]).sum()),
        "errors": int((df["status"] == "error").sum()),
        "interrupted": int((df["status"] == "interrupted").sum()),
        "retries": int((df["retry_of"] != "").sum()),
    }


# ------------------------------------------------------------------- figures

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_DARK, BLUE_LIGHT = "#257de0", "#0e3d7e", "#9dc8f7"


def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 300,
        "savefig.bbox": "tight", "font.family": "sans-serif",
    })


def _watermark(fig, phase):
    return 


def _jitter(n):
    return np.linspace(-0.14, 0.14, n) if n > 1 else np.zeros(n)


def fig_conditions(obs, summary, phase):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.7), sharey=True, layout="constrained")
    for ax, inp in zip(axes, SETS):
        conds = [c for c in ALL_CONDITIONS if in_set(c) == inp]
        for j, c in enumerate(conds):
            vals = obs.loc[obs["condition_id"] == c.id, "E_Wh"].to_numpy()
            ax.scatter(j + _jitter(len(vals)), vals, s=16, color=BLUE, edgecolor="white",
                       linewidth=0.6, zorder=3)
            if len(vals):
                ax.hlines(vals.mean(), j - 0.28, j + 0.28, color=BLUE_DARK, linewidth=2, zorder=4)
        ax.set_xticks(range(4), [f"{c.id}\n{out_set(c)}" for c in conds])
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(f"Input {inp}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("GPU energy per request (Wh)")
    axes[0].set_ylim(bottom=0)
    fig.supxlabel("Condition ID and requested output", fontsize=8, color=INK2)
    fig.suptitle("Energy per request by condition (dots: readings; bar: mean)",
                 fontsize=9, x=0.01, ha="left")
    _watermark(fig, phase)
    return fig


def _effect_rows(ax, labels, means, per_row_points, fmt=None):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, means, height=0.42, color=BLUE_LIGHT, zorder=2)
    for yi, pts in zip(y, per_row_points):
        ax.scatter(pts, np.full(len(pts), yi) + _jitter(len(pts)) * 0.6, s=14, color=BLUE,
                   edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    if fmt is None:  # values are in the report table; no number on every row
        return
    lo, hi = ax.get_xlim()
    pad = (hi - lo) * 0.02
    for yi, m in zip(y, means):
        ax.text(max(m, 0) + pad, yi + 0.3, fmt(m), va="center", fontsize=7, color=INK)


def fig_factor_effects(per_block, overall, phase):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.0), layout="constrained")
    pts = [per_block.loc[per_block["factor"] == f, "effect_Wh"].to_numpy() for f in FLAG_NAMES]
    _effect_rows(ax, [FACTOR_LABELS[f] for f in FLAG_NAMES], overall["mean_Wh"].to_numpy(), pts,
                 lambda m: f"{m:+.4f}")
    ax.set_xlabel("Energy added when enabled (Wh per request)")
    ax.set_title("Mean factor effect (bar) and per-block effects (dots)", loc="left")
    _watermark(fig, phase)
    return fig


def fig_conditional_effects(pairs, cond, phase):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), layout="constrained")
    for ax, f in zip(axes.flat, FLAG_NAMES):
        cf = cond[cond["factor"] == f]
        labels = [f"E{r.on_id}−E{r.off_id}  {r.context}" for r in cf.itertuples()]
        pts = [pairs.loc[(pairs["factor"] == f) & (pairs["off_id"] == r.off_id), "diff_Wh"].to_numpy()
               for r in cf.itertuples()]
        _effect_rows(ax, labels, cf["mean_Wh"].to_numpy(), pts)
        ax.set_title(f"{FACTOR_LABELS[f]}: increment in each context", loc="left")
        ax.set_xlabel("Wh per request")
    _watermark(fig, phase)
    return fig


# -------------------------------------------------------------------- report

def _md_table(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)

    def cell(col, v):
        if isinstance(v, (float, np.floating)):
            return "—" if np.isnan(v) else format(v, floatfmt.get(col, ".4f"))
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(c, v) for c, v in zip(cols, row)) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(root: Path, out_dir: Path, phase: str | None = None) -> dict:
    df = load_trials(root, phase)
    phase = df.attrs["phase"]
    obs = observations(df)
    summary = condition_summary(df, obs)
    pairs = paired_differences(obs)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out_dir / "condition_summary.csv", index=False)
    pairs.to_csv(out_dir / "paired_differences.csv", index=False)
    acct = attempt_accounting(df)

    _style()
    import matplotlib.pyplot as plt
    figs = {"fig_conditions": fig_conditions(obs, summary, phase)}
    sections = []
    if phase != "formal":
        sections.append(f"> **{phase.upper()} DATA — NOT RESULTS.** "
                        "Figures and tables illustrate the analysis pipeline only.\n")
    sections.append(f"# Analysis report ({phase})\n\nSource: `{root}`\n\n"
                    + "Attempt accounting: " + ", ".join(f"{k}={v}" for k, v in acct.items()))

    show = summary[["condition_id", "input", "output", "n_valid", "slots", "mean_Wh", "sd_Wh",
                    "min_Wh", "max_Wh", "mean_elapsed_s", "mean_gpu_W", "mean_text_tokens",
                    "mean_audio_s", "ab_gCO2e", "overall_pass", "overall_pending", "success_per_Wh"]]
    sections.append("## Energy per request by condition\n\n" + _md_table(
        show, {"mean_elapsed_s": ".2f", "mean_gpu_W": ".1f", "mean_text_tokens": ".1f",
               "mean_audio_s": ".2f", "ab_gCO2e": ".4f", "success_per_Wh": ".1f"}))

    if not pairs.empty:
        per_block, overall = factor_effects(pairs)
        cond = conditional_effects(pairs)
        anc = anchors(pairs)
        per_block.to_csv(out_dir / "factor_effects_by_block.csv", index=False)
        overall.to_csv(out_dir / "factor_effects.csv", index=False)
        cond.to_csv(out_dir / "conditional_effects.csv", index=False)
        anc.to_csv(out_dir / "anchor_comparisons.csv", index=False)
        figs["fig_factor_effects"] = fig_factor_effects(per_block, overall, phase)
        figs["fig_conditional_effects"] = fig_conditional_effects(pairs, cond, phase)
        wide = per_block.pivot(index="factor", columns="block", values="effect_Wh").reindex(FLAG_NAMES)
        wide.columns = [f"block {int(b)}" for b in wide.columns]
        incomplete = per_block[per_block["n_pairs"] < 8]
        sections.append("## Factor effects (mean of 8 paired differences per block)\n\n"
                        + _md_table(overall) + "\n\n" + _md_table(wide.reset_index())
                        + ("" if incomplete.empty else
                           f"\n\nBlocks with fewer than 8 pairs: {incomplete.to_dict('records')}"))
        sections.append("## Anchor comparisons\n\n" + _md_table(anc))
        sections.append("## Conditional increments (does the cost depend on other modalities?)\n\n"
                        + _md_table(cond))
    else:
        sections.append("## Factor effects\n\nNo blocked data: paired effects need formal blocks.")

    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png")
        fig.savefig(out_dir / f"{name}.pdf")
        plt.close(fig)
        sections.append(f"![{name}]({name}.png)")
    (out_dir / "report.md").write_text("\n\n".join(sections) + "\n")
    return {"phase": phase, "summary": summary, "pairs": pairs, "accounting": acct}
