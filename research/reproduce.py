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
# The last field is the number of patients contributing the OVERALL
# SURVIVAL estimate, which is not the size of the review. Schwengber
# reports it directly: seven studies, n = 3,337, for OS. Wu does not.
# Wu's review covers 1,084 patients across fourteen studies, but the OS
# estimate is pooled from seven of them and the paper does not say
# which seven or how many patients they contribute; Table 1 lists eight
# studies with OS as an outcome, totalling 888. Using 1,084 there, as
# earlier versions of this script did, silently inflates the
# denominator by at least a fifth.
#
# So it is left as None, and no information-equivalent sample size is
# reported for Wu. HR80 does not depend on the denominator and is still
# reported. Declining to state a quantity that the source does not
# determine is the same discipline the paper is arguing for.
METAS = [
    ("Schwengber 2026 (NSCLC)", 0.86, 0.72, 1.01, 3337),
    ("Wu 2026 (pooled overall survival, seven studies)",
     1.19, 0.97, 1.47, None),
]
ALPHA, POWER = 0.05, 0.80

# The hazard ratio the information-equivalent sample sizes are computed
# at. The Monte Carlo median is 1.0146; this is it rounded, and the
# rounded value is used on purpose, together with the published rounded
# interval endpoints, so that a reader can reproduce every N* below on
# a calculator from figures that appear in print. The two conventions
# differ by about 5%, which is far inside the precision this scaling
# deserves.
TARGET_HR = 1.015

#: Exponents for the sensitivity of the occupancy-to-hazard mapping.
#: beta = 0 is no relationship, 1 is strict proportionality.
BETAS = (0.0, 0.25, 1.0, 4.0, 16.0)

#: Target hazard ratios for the resolution curve.
TARGETS = (1.05, 1.10, 1.20)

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
        scale = (np.log(mde) / np.log(TARGET_HR)) ** 2
        known = n is not None
        pooled.append({
            "name": name, "hr": hr, "lo": lo, "hi": hi, "patients": n,
            "se_log_hr": float(se), "mde": mde,
            "in_reach": float(np.mean(predicted >= mde)),
            "needed": int(round(n * scale)) if known else None,
            "needed_at_upper": (int(round(n * (np.log(mde) / np.log(phi)) ** 2))
                                if known else None),
            "shortfall": (n * scale) / n if known else None,
            "curve": ([(h, int(round(n * (np.log(mde) / np.log(h)) ** 2)))
                       for h in TARGETS] if known else None),
            # Whether the reported interval itself already excludes the
            # target. This is a different question from what the study
            # was powered to detect, and conflating the two was the
            # error this column exists to prevent.
            "interval_excludes_target": hi < TARGET_HR,
            # Whether the source reports a denominator for its OS
            # estimate at all. Where it does not, no N* is given.
            "os_denominator_reported": known,
        })

    q3w = [r for r in rows if r["regimen"] == "20 mg q3w"][0]
    low = [r for r in rows if r["regimen"] == "20 mg q2w"][0]
    std = [r for r in rows if r["regimen"] == "240 mg q2w"][0]
    first = rows[0]

    # The sensitivity series is computed from central inputs rather than
    # from the draws, so that it isolates the effect of the exponent
    # instead of mixing it with parameter uncertainty.
    def occ_central(dose, tau):
        c = dose / (CL_MEDIAN * tau)
        return RO_MAX_MEDIAN * c / (EC50_MEDIAN + c)

    central_ratio = occ_central(240, 14) / occ_central(20, 14)

    # The occupancy ceiling cancels exactly from the ratio, so the
    # hazard mapping is invariant to it even though absolute occupancy
    # is not. Computed rather than asserted: the phase I plateau of
    # 0.72 is not a maximum, and the peak was 0.85, so it matters that
    # the choice does not drive the result.
    def ratio_at(median_ceiling):
        """
        The occupancy ratio, draw by draw, at a given ceiling.

        Reported per draw rather than as a ratio of medians: the
        ceiling cancels exactly inside each draw, whereas the ratio of
        marginal medians shifts slightly because a median of ratios is
        not a ratio of medians.
        """
        rmax = logit_normal(median_ceiling, RO_MAX_SPREAD, SEED + 2)
        def o(dose, tau):
            c = dose / (cl * tau)
            return rmax * c / (ec50 + c)
        r = o(240, 14) / o(20, 14)
        lo_m, hi_m = np.median(o(20, 14)), np.median(o(240, 14))
        return (float(np.median(r)), float(r.min()), float(r.max()),
                float(hi_m / lo_m))

    ceiling_check = [(rm,) + ratio_at(rm) for rm in (0.60, 0.72, 0.85, 0.95)]

    def occ_at_ceiling(cl_draws, ec50_draws, median_ceiling):
        """
        Table 1's occupancy medians recomputed with a different ceiling.

        The ceiling is redrawn at the new median on the same logit
        spread and the same seed, and the same draws of clearance and
        of the half-maximal concentration are reused, so the result is
        a Monte Carlo median directly comparable with Table 1 rather
        than a central-value calculation standing beside it.
        """
        rm = logit_normal(median_ceiling, RO_MAX_SPREAD, SEED + 2)
        out = {}
        for name, dose, tau in REGIMENS:
            c = dose / (cl_draws * tau)
            out[name] = float(np.median(rm * c / (ec50_draws + c)))
        return out

    return {
        "draws": N,
        "rows": rows,
        "target_hr": TARGET_HR,
        "central_ratio": float(central_ratio),
        "ceiling_check": ceiling_check,
        "occ_at_085": occ_at_ceiling(cl, ec50, 0.85),
        "beta_series": [(b, float(central_ratio ** b)) for b in BETAS],
        "span_fold": std["c_avg"] / first["c_avg"],
        "pair_fold": std["c_avg"] / low["c_avg"],
        "pair_gap": std["occupancy"] - low["occupancy"],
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
    print("Occupancy ceiling cancels within each draw")
    print("  %-7s %-16s %-14s %-14s %s"
          % ("ceiling", "per-draw median", "min", "max", "ratio of medians"))
    for rm, med, lo, hi, rom in f["ceiling_check"]:
        print("  %-7.2f %-16.10f %-14.10f %-14.10f %.6f"
              % (rm, med, lo, hi, rom))

    print()
    print("What each pooled estimate could have detected")
    for p in f["pooled"]:
        print()
        print("  %s" % p["name"])
        print("    reported HR %.2f (%.2f - %.2f)%s"
              % (p["hr"], p["lo"], p["hi"],
                 ", %s patients" % f"{p['patients']:,}"
                 if p["os_denominator_reported"] else ""))
        print("    standard error of log HR                : %.5f" % p["se_log_hr"])
        print("    smallest HR detectable at 80%% power     : %.3f" % p["mde"])
        print("    share of the prediction within reach    : %.6f" % p["in_reach"])
        if p["os_denominator_reported"]:
            print("    OS denominator reported                 : %s patients"
                  % f"{p['patients']:,}")
            print("    patients needed at HR %.3f            : %s"
                  % (TARGET_HR, f"{p['needed']:,}"))
            print("    shortfall against what was pooled       : %.0f-fold"
                  % p["shortfall"])
        else:
            print("    OS denominator reported                 : no -- N* not estimable")


if __name__ == "__main__":
    main()


def make_figures(outdir="."):
    """
    Draw the two figures the manuscript carries.

    They live here rather than in a separate plotting script so that
    every number and every curve in the paper comes out of one file.
    """
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = figures()
    INK, TEAL, FAINT = "#15202E", "#2E7D82", "#8694A7"

    # --- Figure 1: the saturating response -------------------------
    # The two 20 mg regimens sit close together on a log axis, so the
    # labels are placed by hand rather than all above the point.
    OFFSET = {"1 mg q3w": (0, 11), "5 mg q3w": (0, 11),
              "20 mg q3w": (-14, -20), "80 mg q3w": (4, 12),
              "20 mg q2w": (16, 10), "240 mg q2w": (0, 12)}

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    c = np.logspace(np.log10(0.05), np.log10(400), 400)
    ax.plot(c, RO_MAX_MEDIAN * c / (EC50_MEDIAN + c), color=INK, lw=1.6,
            zorder=2, label="central binding parameters")
    for r in f["rows"]:
        hi = r["regimen"] in ("20 mg q2w", "240 mg q2w")
        ax.errorbar(r["c_avg"], r["occupancy"],
                    xerr=[[r["c_avg"] - r["c_lo"]], [r["c_hi"] - r["c_avg"]]],
                    yerr=[[r["occupancy"] - r["occ_lo"]],
                          [r["occ_hi"] - r["occupancy"]]],
                    fmt="o", ms=5.5 if hi else 4,
                    color=TEAL if hi else FAINT,
                    ecolor=TEAL if hi else FAINT,
                    elinewidth=1.0, capsize=2.5, zorder=3)
        ax.annotate(r["regimen"], (r["c_avg"], r["occupancy"]),
                    textcoords="offset points",
                    xytext=OFFSET.get(r["regimen"], (0, 11)),
                    ha="center", fontsize=7,
                    color=TEAL if hi else FAINT)
    ax.set_xscale("log")
    ax.set_xlabel("average steady-state concentration (\u00b5g/mL, log scale)",
                  fontsize=8.5)
    ax.set_ylabel("peripheral PD-1 occupancy", fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.18, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure1.png"))
    plt.close(fig)

    # --- Figure 2: resolution against target effect size -----------
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    h = np.linspace(1.004, 1.40, 500)
    colours = [TEAL, "#B07A2A"]
    for (p, col) in zip([x for x in f["pooled"]
                         if x["os_denominator_reported"]], colours):
        short = p["name"].split(" (")[0]
        ax.plot(h, p["patients"] * ((np.log(p["mde"]) / np.log(h)) ** 2),
                color=col, lw=1.6, label=short, zorder=3)
        ax.axhline(p["patients"], color=col, ls=":", lw=1.0, alpha=0.8, zorder=2)
        ax.plot([p["mde"]], [p["patients"]], marker="s", ms=5, color=col, zorder=4)
    ax.axvline(f["target_hr"], color=INK, ls="--", lw=1.0, alpha=0.75, zorder=2)
    ax.annotate("illustrative HR %.3f" % f["target_hr"],
                (f["target_hr"], 3.2e6), textcoords="offset points",
                xytext=(6, 0), fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("target hazard ratio", fontsize=8.5)
    ax.set_ylabel("information-equivalent patients (log scale)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.18, lw=0.6)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figure2.png"))
    plt.close(fig)
    return ["figure1.png", "figure2.png"]
