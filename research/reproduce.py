#!/usr/bin/env python3
"""
Reproduce every figure in "What the evidence on reduced-dose checkpoint
inhibition can and cannot settle".

    python3 reproduce.py

Requires numpy and nothing else. No MechInfer code is imported: this file
is self-contained on purpose, so that the arithmetic can be checked by
anyone without taking the engine on trust. Running it prints the same
numbers the paper states, to the precision the paper states them.

Every input below is a published figure with its source named. No
patient-level data are used and none were available to us.

The two calculations are separate and the second does not depend on the
first being right -- it depends only on the effect size the first
predicts, which a reader who disputes the mechanism can replace with
their own.
"""

import numpy as np

# Draws. The engine's own validation run uses 8,000, which is ample for
# the medians and intervals but leaves the far tail resting on a couple
# of dozen draws; at 200,000 every figure below is stable to the
# precision the paper states it. These are Monte Carlo estimates
# throughout, and the paper rounds them accordingly -- what carries the
# argument is the order of magnitude, not the third digit.
N = 200_000
SEED = 3

# ---------------------------------------------------------------------
# Published inputs
# ---------------------------------------------------------------------

# Nivolumab clearance. The FDA clinical pharmacology review of BLA 125554
# gives 9.5 mL/h (0.228 L/day) with 49.7% CV; the published population
# analysis gives 0.226 L/day with 35% between-subject variability. They
# agree on the centre and differ on the spread. The wider spread is used,
# as a geometric standard deviation of 1.60.
CL_MEDIAN, CL_GSD = 0.228, 1.60

# Concentration at half-maximal PD-1 binding on human T cells, measured
# ex vivo (FDA review of BLA 125554). This is the most consequential
# number in the chain and it is an ex vivo figure used in vivo, so the
# spread is deliberately wide: gsd 2.0 is roughly a four-fold 95% range.
EC50_MEDIAN, EC50_GSD = 0.10, 2.0

# The occupancy plateau the assay reports, which is not the same thing as
# saturation. Brahmer et al. JCO 2010 measured a mean 72% on circulating
# T cells and note the method may understate occupancy.
RO_MAX_MEDIAN, RO_MAX_SPREAD = 0.72, 0.45

# The occupancy required for effect. No study has measured it. A median
# of 0.50 with a logit spread of 1.1 puts the 95% range at about 0.10 to
# 0.90 -- wide, because nothing constrains it.
RO_REQ_MEDIAN, RO_REQ_SPREAD = 0.50, 1.1

# Regimens: flat dose in mg, interval in days.
REGIMENS = [("1 mg q3w", 1, 21), ("5 mg q3w", 5, 21), ("20 mg q3w", 20, 21),
            ("80 mg q3w", 80, 21),
            # The two fortnightly regimens last and adjacent: the
            # detectability comparison below holds the interval fixed
            # and varies only the dose, which is what the trials in
            # the meta-analyses did.
            ("20 mg q2w", 20, 14), ("240 mg q2w", 240, 14)]

# The two pooled reduced-against-standard-dose estimates, each as the
# reported overall-survival hazard ratio, its 95% interval, and the
# number of patients contributing that estimate.
#
# Schwengber et al., JCO Global Oncology 2026, is the larger and the
# better designed of the two: it is the comparison that matters
# (reduced against standard dose, not against chemotherapy), it
# reconstructs pseudo-individual patient data from published curves,
# and it is open access. It is the headline input. Wu et al. is kept
# because the October 2026 note was written against it and the
# conclusion should be seen not to depend on which one is used.
METAS = [
    ("Schwengber 2026 (NSCLC, 7 studies)", 0.86, 0.72, 1.01, 3337),
    ("Wu 2026 (six agents, 22 tumour types)", 1.19, 0.97, 1.47, 1084),
]
ALPHA, POWER = 0.05, 0.80

# The regulator's own simulated exposure for the approved regimen, used
# below as a check on the one-compartment approximation rather than as
# an input to it.
FDA_SIMULATED_CAVG_240_Q2W = 93.74


def lognormal(median, gsd, seed):
    """Draws for a positive quantity stated as a median and a spread."""
    rng = np.random.default_rng(seed)
    return median * np.exp(rng.normal(0.0, np.log(gsd), N))


def logit_normal(median, spread, seed):
    """
    Draws for a fraction.

    A lognormal on a fraction runs past 1 and has to be clipped, which
    piles probability on the boundary and misstates the uncertainty. The
    logit scale does not have that problem.
    """
    rng = np.random.default_rng(seed)
    loc = np.log(median / (1.0 - median))
    return 1.0 / (1.0 + np.exp(-rng.normal(loc, spread, N)))


def interval(draws, mass=0.95):
    lo = (1.0 - mass) / 2.0
    return np.quantile(draws, lo), np.quantile(draws, 1.0 - lo)


def z(p):
    """Standard normal quantile, by bisection, to keep scipy out of this."""
    from math import erf, sqrt
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 0.5 * (1.0 + erf(mid / sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def figures():
    """Every figure the paper states, as data."""
    cl = lognormal(CL_MEDIAN, CL_GSD, SEED)
    ec50 = lognormal(EC50_MEDIAN, EC50_GSD, SEED + 1)
    ro_max = logit_normal(RO_MAX_MEDIAN, RO_MAX_SPREAD, SEED + 2)
    ro_req = logit_normal(RO_REQ_MEDIAN, RO_REQ_SPREAD, SEED + 3)

    rows = []
    occ = {}
    for name, dose, tau in REGIMENS:
        c = dose / (cl * tau)                      # average steady state
        ro = ro_max * c / (ec50 + c)               # Langmuir with a ceiling
        occ[name] = ro
        clo, chi = interval(c)
        rlo, rhi = interval(ro)
        rows.append({
            "regimen": name, "dose_mg": dose, "tau_days": tau,
            "c_avg": float(np.median(c)), "c_lo": float(clo), "c_hi": float(chi),
            "occupancy": float(np.median(ro)),
            "occ_lo": float(rlo), "occ_hi": float(rhi),
            "p_above_required": float(np.mean(ro > ro_req)),
        })

    low, high = occ["20 mg q2w"], occ["240 mg q2w"]
    gamma = np.exp(np.random.default_rng(SEED + 9).normal(0.0, np.log(2.0), N))
    predicted = (high / low) ** gamma
    plo, phi = interval(predicted)

    za, zb = z(1.0 - ALPHA / 2.0), z(POWER)
    pooled = []
    for name, hr, lo, hi, n in METAS:
        se = (np.log(hi) - np.log(lo)) / (2.0 * za)
        mde = float(np.exp((za + zb) * se))
        need = int(round(n * (np.log(mde) / np.log(np.median(predicted))) ** 2))
        pooled.append({
            "name": name, "hr": hr, "lo": lo, "hi": hi, "patients": n,
            "se_log_hr": float(se), "mde": mde,
            "in_reach": float(np.mean(predicted >= mde)),
            "needed": need,
            "needed_at_upper": int(round(n * (np.log(mde) / np.log(phi)) ** 2)),
            "shortfall": need / n,
        })

    q3w = [r for r in rows if r["regimen"] == "20 mg q3w"][0]
    std = [r for r in rows if r["regimen"] == "240 mg q2w"][0]

    return {
        "draws": N,
        "rows": rows,
        "pooled": pooled,
        "predicted_hr": float(np.median(predicted)),
        "predicted_lo": float(plo), "predicted_hi": float(phi),
        "occupancy_gap": std["occupancy"] - q3w["occupancy"],
        "exposure_ratio": (240.0 / 14.0) / (20.0 / 21.0),
        "fda_ratio": std["c_avg"] / FDA_SIMULATED_CAVG_240_Q2W,
        "fda_simulated": FDA_SIMULATED_CAVG_240_Q2W,
    }


def main():
    f = figures()
    print("Table 1  Exposure and occupancy by regimen")
    print("%-12s %-26s %-26s %s"
          % ("regimen", "exposure ug/mL (95%)", "occupancy (95%)",
             "P(above required)"))
    for r in f["rows"]:
        print("%-12s %7.2f  (%6.2f - %7.2f)   %.3f  (%.3f - %.3f)      %.3f"
              % (r["regimen"], r["c_avg"], r["c_lo"], r["c_hi"],
                 r["occupancy"], r["occ_lo"], r["occ_hi"],
                 r["p_above_required"]))

    print()
    print("Exposure ratio, 240 mg q2w over 20 mg q3w : %.1f-fold"
          % f["exposure_ratio"])
    print("Occupancy difference between them         : %.4f"
          % f["occupancy_gap"])
    print("Check against the regulator's simulation  : ratio %.2f"
          % f["fda_ratio"])

    print()
    print("Hazard ratio the mechanism predicts (20 mg vs 240 mg, both q2w)")
    print("  %.4f  (%.4f - %.4f)"
          % (f["predicted_hr"], f["predicted_lo"], f["predicted_hi"]))
    print()
    print("What each pooled estimate could have detected")
    for p in f["pooled"]:
        print()
        print("  %s" % p["name"])
        print("    reported HR %.2f (%.2f - %.2f), %s patients"
              % (p["hr"], p["lo"], p["hi"], f"{p['patients']:,}"))
        print("    standard error of log HR                : %.5f" % p["se_log_hr"])
        print("    smallest HR detectable at 80%% power     : %.3f" % p["mde"])
        print("    share of the prediction within reach    : %.6f" % p["in_reach"])
        print("    patients needed at the predicted median : %s" % f"{p['needed']:,}")
        print("    patients needed at the upper bound      : %s"
              % f"{p['needed_at_upper']:,}")
        print("    shortfall against what was pooled       : %.0f-fold"
              % p["shortfall"])


if __name__ == "__main__":
    main()
