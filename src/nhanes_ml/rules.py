"""Survey-weighted, statistically tested association rules.

Differences from plain ``mlxtend`` Apriori:

1. **Survey weights.** Support, confidence and lift are computed with NHANES
   sample weights, so they describe the US adult population instead of the
   (deliberately unbalanced) sample.
2. **Constrained rules.** Antecedents are drawn only from risk-factor items and
   consequents only from outcome items, so no rule can be true by definition.
3. **Design-based uncertainty.** Confidence intervals come from a Rao–Wu
   rescaling bootstrap that resamples primary sampling units (PSUs) within
   strata, which respects the NHANES cluster design.
4. **Multiple-testing control.** Every candidate rule gets a p-value for
   lift = 1, and Benjamini–Hochberg q-values control the false discovery rate.
5. **Productive rules.** A rule with a multi-item antecedent is kept only if it
   is reliably more confident than every one of its simpler sub-rules (Webb,
   2007). This replaces the ad-hoc "redundant rule" filter.
6. **Permutation check.** Outcomes are shuffled to count how many rules the
   classic support/confidence/lift thresholds would accept from pure noise.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------
def _valid(itemset, exclusive_groups) -> bool:
    for group in exclusive_groups:
        if sum(i in group for i in itemset) > 1:
            return False
    return True


def enumerate_antecedents(items, antecedent_items, weights, exclusive_groups,
                          min_support, max_len=3):
    """All antecedent itemsets (as tuples) whose weighted support ≥ min_support.

    Uses Apriori-style level-wise growth: an itemset is only extended if it is
    itself frequent.
    """
    X = items[antecedent_items].to_numpy(dtype=bool)
    w = np.asarray(weights, dtype=float)
    W = w.sum()
    col = {name: k for k, name in enumerate(antecedent_items)}

    frequent = {}
    level = []
    for name in antecedent_items:
        s = w[X[:, col[name]]].sum() / W
        if s >= min_support:
            frequent[(name,)] = s
            level.append((name,))

    for size in range(2, max_len + 1):
        nxt = set()
        for a, b in combinations(level, 2):
            cand = tuple(sorted(set(a) | set(b), key=antecedent_items.index))
            if len(cand) != size or cand in nxt or not _valid(cand, exclusive_groups):
                continue
            # Apriori property: every (size-1)-subset must be frequent
            if any(sub not in frequent for sub in combinations(cand, size - 1)):
                continue
            nxt.add(cand)
        level = []
        for cand in nxt:
            mask = X[:, [col[i] for i in cand]].all(axis=1)
            s = w[mask].sum() / W
            if s >= min_support:
                frequent[cand] = s
                level.append(cand)
    return frequent


def _indicator(items: pd.DataFrame, itemset) -> np.ndarray:
    if len(itemset) == 0:
        return np.ones(len(items), dtype=bool)
    return items[list(itemset)].to_numpy(dtype=bool).all(axis=1)


def mine_rules(items: pd.DataFrame, weights, antecedent_items, consequent_items,
               exclusive_groups=(), min_support=0.02, max_len=3) -> pd.DataFrame:
    """Weighted rules {antecedent} → {single outcome}.

    ``min_support`` applies to both the antecedent and the full rule.
    """
    w = np.asarray(weights, dtype=float)
    W = w.sum()
    ants = enumerate_antecedents(items, antecedent_items, w, exclusive_groups,
                                 min_support, max_len)
    rows = []
    cons_ind = {c: items[c].to_numpy(dtype=bool) for c in consequent_items}
    cons_sup = {c: w[v].sum() / W for c, v in cons_ind.items()}
    cons_sup_unw = {c: v.mean() for c, v in cons_ind.items()}
    for ant, ant_sup in ants.items():
        a = _indicator(items, ant)
        for c in consequent_items:
            joint = a & cons_ind[c]
            sup = w[joint].sum() / W
            if sup < min_support:
                continue
            conf = sup / ant_sup
            lift = conf / cons_sup[c]
            conf_unw = joint.sum() / a.sum()
            rows.append({
                "antecedent": ant,
                "consequent": c,
                "n_items": len(ant),
                "n_antecedent": int(a.sum()),
                "n_rule": int(joint.sum()),
                "antecedent_support": ant_sup,
                "consequent_support": cons_sup[c],
                "support": sup,
                "confidence": conf,
                "lift": lift,
                "leverage": sup - ant_sup * cons_sup[c],
                "conviction": (1 - cons_sup[c]) / (1 - conf) if conf < 1 else np.inf,
                "lift_unweighted": conf_unw / cons_sup_unw[c],
            })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("lift", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Survey bootstrap
# ---------------------------------------------------------------------------
def rao_wu_replicate_weights(strata, psu, weights, n_boot=500, seed=42) -> np.ndarray:
    """Rao–Wu (1988) rescaling bootstrap replicate weights, shape (n_boot, n).

    In each stratum with n_h PSUs, n_h − 1 PSUs are drawn with replacement and
    each person's weight is multiplied by (n_h / (n_h − 1)) × (times their PSU
    was drawn).
    """
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    psu = np.asarray(psu)
    w = np.asarray(weights, dtype=float)
    reps = np.empty((n_boot, len(w)))
    groups = [(np.unique(psu[strata == h]), strata == h) for h in np.unique(strata)]
    for b in range(n_boot):
        mult = np.zeros(len(w))
        for psus, in_h in groups:
            n_h = len(psus)
            if n_h < 2:
                mult[in_h] = 1.0
                continue
            draws = rng.choice(psus, size=n_h - 1, replace=True)
            counts = {p: (draws == p).sum() for p in psus}
            factor = n_h / (n_h - 1)
            for p in psus:
                mult[in_h & (psu == p)] = factor * counts[p]
        reps[b] = w * mult
    return reps


def _df_design(strata, psu) -> int:
    """Design degrees of freedom: #PSUs − #strata."""
    pairs = pd.DataFrame({"s": strata, "p": psu}).drop_duplicates()
    return max(len(pairs) - pairs["s"].nunique(), 1)


def bootstrap_rules(rules: pd.DataFrame, items: pd.DataFrame, rep_weights: np.ndarray,
                    strata, psu, min_support=0.02, alpha=0.05) -> tuple[pd.DataFrame, dict]:
    """Add design-based CIs, p-values, FDR q-values and bootstrap stability.

    Returns the augmented table and a dict of replicate confidences keyed by
    (antecedent, consequent), which ``flag_productive`` uses.
    """
    rules = rules.copy()
    R = rep_weights  # (B, n)
    tot = R.sum(axis=1)  # (B,)

    ant_keys = sorted({a for a in rules["antecedent"]} |
                      {sub for a in rules["antecedent"]
                       for k in range(len(a)) for sub in combinations(a, k)},
                      key=lambda t: (len(t), t))
    A = np.column_stack([_indicator(items, a) for a in ant_keys]).astype(float)
    ant_rep = (R @ A) / tot[:, None]  # (B, n_ant)
    ant_idx = {a: k for k, a in enumerate(ant_keys)}

    cons_list = sorted(rules["consequent"].unique())
    Cm = items[cons_list].to_numpy(dtype=float)
    cons_rep = (R @ Cm) / tot[:, None]
    cons_idx = {c: k for k, c in enumerate(cons_list)}

    # Joint supports for every (antecedent incl. sub-antecedents, consequent)
    pairs = [(a, c) for a in ant_keys for c in cons_list]
    J = np.column_stack([A[:, ant_idx[a]] * Cm[:, cons_idx[c]] for a, c in pairs])
    joint_rep = (R @ J) / tot[:, None]
    conf_rep = {}
    for k, (a, c) in enumerate(pairs):
        with np.errstate(divide="ignore", invalid="ignore"):
            conf_rep[(a, c)] = joint_rep[:, k] / ant_rep[:, ant_idx[a]]
    pair_idx = {p: k for k, p in enumerate(pairs)}

    df = _df_design(strata, psu)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    lo_l, hi_l, lo_c, hi_c, pvals, stab, se_l = [], [], [], [], [], [], []
    for _, r in rules.iterrows():
        key = (r["antecedent"], r["consequent"])
        conf_b = conf_rep[key]
        lift_b = conf_b / cons_rep[:, cons_idx[r["consequent"]]]
        sup_b = joint_rep[:, pair_idx[key]]
        log_lift_b = np.log(lift_b[lift_b > 0])
        se = log_lift_b.std(ddof=1)
        est = np.log(r["lift"])
        se_l.append(se)
        lo_l.append(np.exp(est - tcrit * se))
        hi_l.append(np.exp(est + tcrit * se))
        lo_c.append(np.nanpercentile(conf_b, 100 * alpha / 2))
        hi_c.append(np.nanpercentile(conf_b, 100 * (1 - alpha / 2)))
        pvals.append(2 * stats.t.sf(abs(est / se), df) if se > 0 else 0.0)
        stab.append(np.mean((lift_b > 1) & (sup_b >= min_support)))
    rules["se_log_lift"] = se_l
    rules["lift_lo"] = lo_l
    rules["lift_hi"] = hi_l
    rules["confidence_lo"] = lo_c
    rules["confidence_hi"] = hi_c
    rules["p_value"] = pvals
    rules["q_value"] = benjamini_hochberg(np.array(pvals))
    rules["stability"] = stab
    return rules, conf_rep


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR-adjusted q-values."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def flag_productive(rules: pd.DataFrame, conf_rep: dict, level=0.95) -> pd.DataFrame:
    """Mark rules that beat all their sub-rules (Webb's productive rules).

    ``improvement`` is the confidence gain over the best sub-rule, using the
    bootstrap mean of each sub-rule's confidence (the empty antecedent counts
    as a sub-rule, so it is the base rate for one-item rules).
    ``p_productive`` is the share of bootstrap replicates in which the rule's
    confidence exceeds every sub-rule's. A rule is productive when this is
    at least ``level``.
    """
    rules = rules.copy()
    imp, prob = [], []
    for _, r in rules.iterrows():
        a, c = r["antecedent"], r["consequent"]
        subs = [s for k in range(len(a)) for s in combinations(a, k)]
        sub_conf = np.column_stack([conf_rep[(s, c)] for s in subs])
        own = conf_rep[(a, c)]
        best_point = max(np.nanmean(conf_rep[(s, c)]) for s in subs)
        imp.append(r["confidence"] - best_point)
        prob.append(np.mean(own > np.nanmax(sub_conf, axis=1)))
    rules["improvement"] = imp
    rules["p_productive"] = prob
    rules["productive"] = rules["p_productive"] >= level
    return rules


# ---------------------------------------------------------------------------
# Permutation null
# ---------------------------------------------------------------------------
def permutation_null(items: pd.DataFrame, weights, antecedent_items, consequent_items,
                     exclusive_groups, min_support, min_confidence, min_lift,
                     n_perm=100, max_len=3, seed=42) -> np.ndarray:
    """Number of rules passing classic thresholds when outcomes are shuffled.

    Shuffling whole outcome rows keeps the outcome prevalences and the
    risk-factor structure but breaks any real link between them, so every rule
    that passes is a false positive.
    """
    rng = np.random.default_rng(seed)
    counts = []
    outcome = items[consequent_items].to_numpy()
    for _ in range(n_perm):
        perm = items.copy()
        perm[consequent_items] = outcome[rng.permutation(len(items))]
        r = mine_rules(perm, weights, antecedent_items, consequent_items,
                       exclusive_groups, min_support, max_len)
        if r.empty:
            counts.append(0)
            continue
        counts.append(int(((r["confidence"] >= min_confidence) & (r["lift"] >= min_lift)).sum()))
    return np.array(counts)


def classic_pass(rules: pd.DataFrame, min_confidence, min_lift) -> pd.Series:
    return (rules["confidence"] >= min_confidence) & (rules["lift"] >= min_lift)
