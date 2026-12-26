"""Analysis tests on exactly known energies (no noise), written through the real CSV path."""

import pytest

pd = pytest.importorskip("pandas")

from mmio import analysis, records  # noqa: E402
from mmio import schedule as sch  # noqa: E402
from mmio.conditions import Condition  # noqa: E402

COEF = {"speech_in": 0.003, "image_in": 0.005, "speech_out": 0.15, "image_out": 0.6}
BASE = 0.02


def energy(c: Condition, interaction: float = 0.0) -> float:
    e = BASE + sum(v * getattr(c, k) for k, v in COEF.items())
    return e + interaction * (c.speech_out and c.image_out)


def write_run(tmp_path, interaction=0.0, phase="formal", extra=None):
    plan = sch.make_plan()
    path = tmp_path / sch.SESSIONS_DIR / "s1" / "trials.csv"
    path.parent.mkdir(parents=True)
    n = 0
    for slot in sch.slots(plan):
        c = Condition.from_id(slot.condition_id)
        n += 1
        e = energy(c, interaction) + 0.001 * slot.block  # block offset cancels in pairs
        records.append_row(path, {
            "phase": phase, "session_id": "s1", "attempt_id": f"a{n}", "block": slot.block,
            "position": slot.position, "group_size": 1, "condition_id": c.id, **c.flags(),
            "status": "ok", "telemetry_valid": True, "elapsed_s": 1.0, "gpu_Wh": e,
            "combined_Wh": e * 1.2, "nvml_gpu_Wh": e,
            **records.initial_verdicts(c.flags(), {"text": True, "speech": True, "image": True}),
        })
    for r in extra or []:
        records.append_row(path, r)
    return tmp_path


def test_additive_effects_recovered_exactly(tmp_path):
    df = analysis.load_trials(write_run(tmp_path))
    obs = analysis.observations(df)
    pairs = analysis.paired_differences(obs)
    assert len(pairs) == 5 * 4 * 8
    per_block, overall = analysis.factor_effects(pairs)
    assert (per_block["n_pairs"] == 8).all()
    for f, v in COEF.items():
        assert overall.set_index("factor").loc[f, "mean_Wh"] == pytest.approx(v)
    cond = analysis.conditional_effects(pairs)
    for f, v in COEF.items():
        assert cond[cond["factor"] == f]["mean_Wh"].to_numpy() == pytest.approx([v] * 8)
    anc = analysis.anchors(pairs).set_index("comparison")
    assert anc.loc["E2 − E1", "mean_Wh"] == pytest.approx(COEF["speech_out"])
    assert anc.loc["E16 − E14", "mean_Wh"] == pytest.approx(COEF["image_out"])


def test_interaction_shows_in_conditional_table(tmp_path):
    d = 0.05
    obs = analysis.observations(analysis.load_trials(write_run(tmp_path, interaction=d)))
    cond = analysis.conditional_effects(analysis.paired_differences(obs))
    img = cond[cond["factor"] == "image_out"]
    for r in img.itertuples():
        spoken = Condition.from_id(r.off_id).speech_out
        assert r.mean_Wh == pytest.approx(COEF["image_out"] + (d if spoken else 0))
    anc = analysis.anchors(analysis.paired_differences(obs)).set_index("comparison")
    assert anc.loc["E16 − E14", "mean_Wh"] == pytest.approx(COEF["image_out"] + d)


def test_failed_attempt_excluded_and_retry_used(tmp_path):
    # Re-run block 1 position 1 twice more: an invalid reading, then a valid one.
    # The first valid attempt in the slot (the original) must be the observation.
    plan = sch.make_plan()
    s = sch.slots(plan)[0]
    c = Condition.from_id(s.condition_id)
    base = {"phase": "formal", "session_id": "s1", "block": s.block, "position": s.position,
            "group_size": 1, "condition_id": c.id, **c.flags(), "status": "ok",
            "elapsed_s": 1.0, "combined_Wh": 1.0}
    extra = [{**base, "attempt_id": "x1", "telemetry_valid": False, "gpu_Wh": None},
             {**base, "attempt_id": "x2", "telemetry_valid": True, "gpu_Wh": 9.9, "retry_of": "x1"}]
    df = analysis.load_trials(write_run(tmp_path, extra=extra))
    obs = analysis.observations(df)
    assert len(obs) == 80
    assert "x2" not in set(obs["attempt_id"])
    acct = analysis.attempt_accounting(df)
    assert acct["attempts"] == 82 and acct["ok_invalid_telemetry"] == 1 and acct["retries"] == 1


def test_phases_are_never_mixed(tmp_path):
    write_run(tmp_path)
    other = tmp_path / "other"
    write_run(other, phase="synthetic")
    with pytest.raises(ValueError, match="several phases"):
        analysis.load_trials(tmp_path)
    assert analysis.load_trials(tmp_path, phase="formal").attrs["phase"] == "formal"


def test_group_size_divides_energy(tmp_path):
    root = write_run(tmp_path)
    csv = root / sch.SESSIONS_DIR / "s1" / "trials.csv"
    df = pd.read_csv(csv, dtype=str, keep_default_na=False)
    df["group_size"] = "4"
    df.to_csv(csv, index=False)
    obs = analysis.observations(analysis.load_trials(root))
    one = obs[(obs["condition_id"] == 1) & (obs["block"] == 1)]["E_Wh"].iloc[0]
    assert one == pytest.approx((BASE + 0.001) / 4)


def test_full_run_writes_report(tmp_path):
    root = write_run(tmp_path)
    res = analysis.run(root, tmp_path / "out")
    for f in ("report.md", "fig_conditions.png", "fig_factor_effects.pdf",
              "conditional_effects.csv", "anchor_comparisons.csv"):
        assert (tmp_path / "out" / f).exists(), f
    assert res["summary"]["n_valid"].tolist() == [5] * 16


def test_success_per_wh_counts_failed_responses_energy(tmp_path):
    df = analysis.load_trials(write_run(tmp_path))
    one = df["condition_id"] == 1
    df.loc[one, "verdict_overall"] = ["pass", "pass", "pass", "fail", "fail"]
    obs = analysis.observations(df)
    s = analysis.condition_summary(df, obs).set_index("condition_id")["success_per_Wh"]
    assert s[1] == pytest.approx(3 / obs.loc[obs["condition_id"] == 1, "E_Wh"].sum())
    assert pd.isna(s[2])  # still pending: not scored, so not reported
