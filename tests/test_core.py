"""Unit tests for the statistical core. They use synthetic data, so no NHANES files are needed.

Run from the project root:  python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nhanes_ml import clustering as K  # noqa: E402
from nhanes_ml import features as F  # noqa: E402
from nhanes_ml import modeling as M  # noqa: E402
from nhanes_ml import rules as R  # noqa: E402


@pytest.fixture
def toy_items():
    rng = np.random.default_rng(0)
    n = 2000
    a = rng.random(n) < 0.4
    b = rng.random(n) < 0.5
    c = rng.random(n) < 0.3
    # outcome strongly linked to a & b
    y = rng.random(n) < np.where(a & b, 0.6, 0.15)
    return pd.DataFrame({"a": a, "b": b, "c": c, "y": y}).astype(int)


def test_unit_weights_match_mlxtend(toy_items):
    mlx = pytest.importorskip("mlxtend.frequent_patterns")
    ours = R.mine_rules(toy_items, np.ones(len(toy_items)), ["a", "b", "c"], ["y"],
                        min_support=0.01, max_len=3)
    fi = mlx.apriori(toy_items.astype(bool), min_support=0.01, use_colnames=True)
    ref = mlx.association_rules(fi, metric="lift", min_threshold=0)
    ref = ref[ref["consequents"] == frozenset({"y"})]
    for _, r in ours.iterrows():
        match = ref[ref["antecedents"] == frozenset(r["antecedent"])]
        assert len(match) == 1
        assert r["support"] == pytest.approx(match["support"].iloc[0])
        assert r["confidence"] == pytest.approx(match["confidence"].iloc[0])
        assert r["lift"] == pytest.approx(match["lift"].iloc[0])


def test_weights_change_support(toy_items):
    w = np.where(toy_items["a"] == 1, 3.0, 1.0)
    r = R.mine_rules(toy_items, w, ["a"], ["y"], min_support=0.0, max_len=1)
    expected = (w * toy_items["a"] * toy_items["y"]).sum() / w.sum()
    assert r["support"].iloc[0] == pytest.approx(expected)


def test_exclusive_groups_never_combined(toy_items):
    r = R.mine_rules(toy_items, np.ones(len(toy_items)), ["a", "b", "c"], ["y"],
                     exclusive_groups=[["a", "b"]], min_support=0.0, max_len=3)
    assert not any({"a", "b"} <= set(ant) for ant in r["antecedent"])


def test_benjamini_hochberg_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # sorted: .005 .01 .03 .04 -> ×4/rank: .02 .02 .04 .04
    np.testing.assert_allclose(R.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_rao_wu_two_psu_strata():
    strata = np.repeat([1, 2], 4)
    psu = np.tile([1, 1, 2, 2], 2)
    w = np.ones(8)
    reps = R.rao_wu_replicate_weights(strata, psu, w, n_boot=20, seed=1)
    for b in range(20):
        for h in (1, 2):
            m = strata == h
            per_psu = {p: set(reps[b, m & (psu == p)]) for p in (1, 2)}
            # with 2 PSUs, one PSU gets multiplier 2 and the other 0
            assert sorted(v.pop() for v in per_psu.values()) == [0.0, 2.0]


def test_productive_flags_passenger_items(toy_items):
    strata = np.repeat(np.arange(10), 200)
    psu = np.tile(np.repeat([1, 2], 100), 10)
    w = np.ones(len(toy_items))
    rules = R.mine_rules(toy_items, w, ["a", "b", "c"], ["y"], min_support=0.01, max_len=3)
    reps = R.rao_wu_replicate_weights(strata, psu, w, n_boot=200, seed=0)
    rules, conf = R.bootstrap_rules(rules, toy_items, reps, strata, psu, 0.01)
    rules = R.flag_productive(rules, conf)
    get = lambda ant: rules[rules["antecedent"] == ant].iloc[0]
    assert bool(get(("a", "b"))["productive"])          # real interaction
    assert not bool(get(("a", "b", "c"))["productive"])  # c is noise


def test_outcome_items_are_mutually_exclusive():
    df = pd.DataFrame({
        "age": [25, 45, 65, 70], "male": [1, 0, 1, 0], "RIDRETH3": [3, 4, 6, 1],
        "bmi": [22, 27, 33, 41], "waist": [80, 95, 110, 120], "sbp": [110, 135, 120, 150],
        "dbp": [70, 85, 75, 95], "trig": [90, 160, 200, 120], "hdl": [60, 45, 35, 55],
        "income_ratio": [3, 1.0, 2, 0.8],
        "a1c": [5.2, 5.9, 7.0, 5.5], "fpg": [90, 105, 140, 99], "told_diabetes": [0, 0, 0, 1],
    })
    it = F.build_items(df)
    assert (it[["glyc_diabetes", "glyc_prediabetes", "glyc_normal"]].sum(axis=1) == 1).all()
    assert it["undiagnosed_diabetes"].tolist() == [0, 0, 1, 0]
    assert it["glyc_diabetes"].tolist() == [0, 0, 1, 1]
    assert not set(F.OUTCOME_ITEMS) & set(F.RISK_ITEMS)


def test_ada_style_score():
    X = pd.DataFrame({"age": [30, 65], "male": [0, 1], "sbp": [120, 150], "dbp": [70, 80], "bmi": [22, 41]})
    # 30F normal: 0 ; 65M, high BP, BMI 41: 3 + 1 + 1 + 3 = 8
    assert M.ada_style_score(X).tolist() == [0, 8]


def test_cluster_names_unique():
    cent = pd.DataFrame({
        "bmi": [25, 27, 35, 32], "waist": [87, 95, 114, 111], "sbp": [110, 137, 120, 125],
        "dbp": [67, 83, 77, 77], "a1c": [5.3, 5.5, 5.7, 9.1], "fpg": [96, 101, 105, 214],
        "trig": [74, 99, 132, 179], "hdl": [56, 66, 46, 45], "tchol": [174, 213, 187, 194],
    })
    names = K.name_clusters(cent)
    assert names == {3: "Hyperglycemic", 1: "Hypertensive", 0: "Lean, low-risk", 2: "Obese, dyslipidemic"}


# --- subgroups -------------------------------------------------------------------
def test_weighted_quantile_and_cutoff_yield():
    from nhanes_ml import subgroups as SG
    assert SG.weighted_quantile([1, 2, 3, 100], [1, 1, 1, 0], 0.5) == 2
    df = pd.DataFrame({"race": ["A", "A", "A", "B"], "y": [1, 1, 0, 1], "weight": [1.0, 3.0, 1.0, 1.0]})
    out = SG.cutoff_yield(df, "y", pd.Series([True, False, True, True]), "rule").set_index("group")
    # group A: cases weigh 1 + 3, flagged case weighs 1 → sensitivity 0.25; flagged weigh 2, 1 is a case → PPV 0.5
    assert out.loc["A", "sensitivity"] == pytest.approx(0.25)
    assert out.loc["A", "ppv"] == pytest.approx(0.5)
    assert out.loc["All adults", "sensitivity"] == pytest.approx(2 / 5)


def test_asian_cutoffs_are_lower():
    from nhanes_ml import config as C
    assert C.ASIAN_BMI_OVERWEIGHT < C.BMI_OVERWEIGHT and C.ASIAN_BMI_OBESE < C.BMI_OBESE
    assert C.ASIAN_WAIST_HIGH_MALE < C.WAIST_HIGH_MALE and C.ASIAN_WAIST_HIGH_FEMALE < C.WAIST_HIGH_FEMALE
