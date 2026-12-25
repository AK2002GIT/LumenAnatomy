"""Collect every stored version of the primary statistic into one table and draw it.

Run from the repository root:  python scripts/all_versions_summary.py
"""
import os, csv, traceback

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS    = os.path.join(RESULTS, "figures")
LOGS    = os.path.join(RESULTS, "logs")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

LOGPATH = os.path.join(LOGS, "all_versions_summary_section1_specification_curve.txt")
_log = open(LOGPATH, "a", encoding="utf-8")
def L(msg=""):
    print(msg)
    _log.write(str(msg) + "\n")
    _log.flush()

SOURCES = [
    ("comparison_primary.csv",   "primary"),
    ("comparison_secondary.csv", "secondary"),
    ("comparison_checks.csv",    "planned checks"),
    ("sensitivity_checks.csv",    "sensitivity checks"),
]
PRIMARY = "primary, 73 quantitative rows"

def tofloat(s):
    try:
        if s is None or str(s).strip() == "":
            return None
        return float(s)
    except ValueError:
        return None

try:

    rows = []
    for fname, srclabel in SOURCES:
        path = os.path.join(RESULTS, fname)
        if not os.path.exists(path):
            raise FileNotFoundError("missing required input: " + path)
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rdr = csv.DictReader(fh)
            for col in ("set", "quantity", "value", "lig_lo", "lig_hi",
                        "bar_lo", "bar_hi", "wider"):
                if col not in rdr.fieldnames:
                    raise ValueError(fname + " has no column '" + col + "'")
            n = 0
            for r in rdr:
                if (r.get("quantity") or "").strip() != "P2_minus_P1":
                    continue
                r["source_file"] = fname
                r["source_analysis"] = srclabel
                rows.append(r)
                n += 1
        L("  %-20s %3d rows with quantity P2_minus_P1" % (fname, n))

    L("")
    L("TOTAL SPECIFICATIONS COLLECTED: %d" % len(rows))

    out = []
    for r in rows:
        w = (r.get("wider") or "").strip().lower()
        lig_lo, lig_hi = tofloat(r.get("lig_lo")), tofloat(r.get("lig_hi"))
        bar_lo, bar_hi = tofloat(r.get("bar_lo")), tofloat(r.get("bar_hi"))
        val = tofloat(r.get("value"))
        if w == "whole-ligand":
            lo, hi = lig_lo, lig_hi
        elif w == "whole-barrel":
            lo, hi = bar_lo, bar_hi
        else:
            lo, hi = None, None
        note  = (r.get("note") or "").strip()
        label = (r.get("label") or "").strip()
        degen = ("degenerate" in note.lower()) or (w not in ("whole-ligand", "whole-barrel"))
        if (lig_lo is not None and lig_hi is not None and val is not None
                and lig_lo == lig_hi == val):
            degen = True
        out.append({
            "set": (r.get("set") or "").strip(),
            "source_file": r["source_file"],
            "source_analysis": r["source_analysis"],
            "value": val,
            "wider": r.get("wider", ""),
            "wider_lo": lo,
            "wider_hi": hi,
            "label": label,
            "labelled": label != "",
            "degenerate": degen,
            "post_hoc_in_source": "post hoc" in (r.get("set") or ""),
            "note": note,
        })

    prim_val = None
    for o in out:
        if o["set"] == PRIMARY:
            prim_val = o["value"]
    for o in out:
        o["same_value_as_primary"] = (
            prim_val is not None and o["value"] is not None
            and abs(o["value"] - prim_val) < 1e-9)

    out.sort(key=lambda o: (o["value"] is None, o["value"]))
    for i, o in enumerate(out, start=1):
        o["rank_by_value"] = i

    cols = ["rank_by_value", "set", "source_file", "source_analysis", "value",
            "wider", "wider_lo", "wider_hi", "label", "labelled",
            "degenerate", "post_hoc_in_source", "same_value_as_primary", "note"]
    outpath = os.path.join(RESULTS, "all_versions.csv")
    with open(outpath, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=cols)
        wtr.writeheader()
        for o in out:
            wtr.writerow({c: o.get(c) for c in cols})
    L("table written: " + outpath)

    core = [o for o in out if o["labelled"] and not o["degenerate"]
            and o["value"] is not None]
    L("")
    L("-" * 78)
    L("THE SPREAD, over %d labelled non-degenerate specifications" % len(core))
    L("-" * 78)
    if core:
        lo_row = min(core, key=lambda o: o["value"])
        hi_row = max(core, key=lambda o: o["value"])
        L("MINIMUM  %+.4f   %s   [%s]" % (lo_row["value"], lo_row["set"], lo_row["label"]))
        L("MAXIMUM  %+.4f   %s   [%s]" % (hi_row["value"], hi_row["set"], hi_row["label"]))
        if prim_val is not None:
            L("PRIMARY  %+.4f   %s" % (prim_val, PRIMARY))
            nb = sum(1 for o in core if o["value"] < prim_val)
            na = sum(1 for o in core if o["value"] > prim_val)
            L("The primary sits with %d labelled specifications below it and %d above it."
              % (nb, na))
    L("")
    L("EVERY LABELLED NON-DEGENERATE SPECIFICATION, lowest first:")
    for o in core:
        iv = ("[%+.4f to %+.4f]" % (o["wider_lo"], o["wider_hi"])
              if o["wider_lo"] is not None and o["wider_hi"] is not None else "[no interval]")
        L("  %+.4f %-22s %-18s %s%s"
          % (o["value"], iv, o["label"], o["set"][:46],
             "  post hoc" if o["post_hoc_in_source"] else ""))

    L("")
    L("LABEL COUNTS over all %d specifications:" % len(out))
    counts = {}
    for o in out:
        k = o["label"] if o["label"] else "(no label)"
        counts[k] = counts.get(k, 0) + 1
    for k in sorted(counts, key=lambda k: -counts[k]):
        L("  %-40s %3d" % (k, counts[k]))
    L("")
    L("Degenerate-bootstrap specifications kept but excluded from min and max: %d"
      % sum(1 for o in out if o["degenerate"]))
    L("Specifications already marked post hoc in their source: %d"
      % sum(1 for o in out if o["post_hoc_in_source"]))

    L("")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        f = [o for o in out if o["value"] is not None]
        colours = {"Geometry better": "#1b6ca8", "Docking better": "#b03030",
                   "Inconclusive": "#7a7a7a"}
        fig, ax = plt.subplots(figsize=(9, max(4, 0.26 * len(f))))
        for i, o in enumerate(f):
            c = colours.get(o["label"], "#c9c9c9")
            if o["wider_lo"] is not None and o["wider_hi"] is not None and not o["degenerate"]:
                ax.plot([o["wider_lo"], o["wider_hi"]], [i, i], color=c, lw=1.4, alpha=0.8)
            ax.plot(o["value"], i, "x" if o["degenerate"] else "o", color=c, ms=5)
        ax.axvline(0.0, color="black", lw=0.8)
        if prim_val is not None:
            ax.axvline(prim_val, color="#1b6ca8", lw=0.9, ls="--")
        ax.set_yticks(range(len(f)))
        ax.set_yticklabels([o["set"] if len(o["set"]) <= 52 else o["set"][:49] + "..."
                            for o in f], fontsize=6)
        ax.set_xlabel("GEOM minus DOCK (Spearman difference), wider bootstrap interval")
        ax.set_title("DRAFT. Specification curve. No new number.\n"
                     "Every docking value carries 'failed pose control'. "
                     "x = degenerate bootstrap.", fontsize=8)
        ax.invert_yaxis()
        fig.tight_layout()
        figpath = os.path.join(FIGS, "fig_specification_curve_DRAFT.png")
        fig.savefig(figpath, dpi=200)
        plt.close(fig)
        L("draft figure written: " + figpath)
    except ImportError as e:
        L("FIGURE SKIPPED, matplotlib is not installed (%s)." % e)

except Exception as e:
    L("")
    L("ERROR: %s: %s" % (type(e).__name__, e))
    L(traceback.format_exc())
    raise
finally:
    _log.write("# ---- END OF SECTION 1 ----\n")
    _log.close()
    print("# ---- END OF SECTION 1 ----")
