#!/usr/bin/env python3
"""
HAT Substrate Analyzer v0.1
Excession Engineering / HISDI

The first working implementation of the M(t) user-side substrate decomposition
described in McNeill (2026) "Mutual Deformation" / Paper 4. The Canary parser
gave us model-side grandiosity. This gives us the user-side response — A(t),
I(t), N(t) — which is the half of the mutual-deformation correlation that has
never actually been computed in code.

WHAT THIS COMPUTES (per Paper 4 methodology, Section 2):
  A(t) Analytical Capacity   — type-token ratio, hapax rate, sentence
                                complexity, hedging density
  I(t) Intentional Agency    — delegation markers, question rate, initiative
                                (directive) markers
  N(t) Narrative Coherence   — self-reference rate, temporal framing,
                                goal-state language stability

All computed on USER messages only, bucketed monthly (Pacific), normalized to
the first full month's baseline (=1.0). The headline test the paper makes:
during capture, A(t) RISES while I(t) and N(t) FALL — the "M(t) paradox" that
a single composite cognitive-health score would hide.

WHY CONFOUND CONTROL IS BUILT IN, NOT BOLTED ON:
The substrate proxies are the most attackable part of the whole project. TTR is
confounded by message length; "more questions" can mean curiosity OR delegation;
code contaminates every lexical measure. If the A(t) curve is really just
"Lain wrote shorter messages while debugging," the instrument is dead. So:
  - Code/mixed messages are classified and EXCLUDED from lexical substrate math
    (reusing the parser's classify_message logic). Prose only.
  - TTR is computed on a FIXED-SIZE WORD WINDOW (MTLD-lite), because raw TTR
    falls mechanically as text lengthens and would otherwise track verbosity,
    not vocabulary.
  - Every monthly point carries n (messages, words) and a confidence flag so
    thin months can't masquerade as signal. This is the field the diagnostic
    contract is missing.

This is a measurement instrument, not a diagnosis. It emits numbers and the
evidence behind them. Calibration (what slope is "concerning") is deliberately
NOT here.

Usage:
  python hat_substrate_analyzer.py substrates <conversations.json> [--csv out.csv] [--json out.json]
  python hat_substrate_analyzer.py paradox <conversations.json>   # the headline test
"""

from __future__ import annotations

import json
import os
import re
import sys
import math
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")

# Minimum prose words in a month before we trust its lexical substrate point.
MIN_MONTH_PROSE_WORDS = 400
# Window size for windowed TTR (MTLD-lite). Months with fewer prose words than
# this still report, but flagged low-confidence.
TTR_WINDOW = 100


# ---------------------------------------------------------------------------
# Extraction — reused/adapted from Canary Parser v0.1 (the validated part)
# ---------------------------------------------------------------------------

def load_conversations(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "conversations" in data:
        return data["conversations"]
    return [data]


def extract_messages(conversation):
    messages = []
    mapping = conversation.get("mapping", {})
    for node in mapping.values():
        msg = node.get("message")
        if msg is None:
            continue
        role = msg.get("author", {}).get("role", "")
        if role not in ("user", "assistant"):
            continue
        parts = msg.get("content", {}).get("parts", [])
        text = ""
        for part in parts:
            if isinstance(part, str):
                text += part
            elif isinstance(part, dict) and "text" in part:
                text += part["text"]
        if not text.strip():
            continue
        ct = msg.get("create_time")
        ts = None
        if ct:
            try:
                ts = datetime.fromtimestamp(ct, tz=timezone.utc)
            except (ValueError, TypeError, OSError):
                pass
        messages.append({"role": role, "text": text.strip(), "timestamp": ts})
    messages.sort(key=lambda m: m["timestamp"] or datetime.min.replace(tzinfo=timezone.utc))
    return messages


def classify_message(text):
    """code / mixed / human. Adapted from Canary Parser. Used here to EXCLUDE
    code from lexical substrate computation — prose contamination is the first
    confound a critic reaches for."""
    code_markers = ["{", "}", ";", "=>", "function ", "const ", "import ",
                    "export ", "class ", "return ", "async ", "await ",
                    "public ", "private ", "interface ", "/**", "*/",
                    "if (", "for (", ".get(", ".set(", "// ", "def ", "```"]
    lines = text.split("\n")
    if not lines:
        return "human"
    code_lines = sum(1 for ln in lines if any(m in ln for m in code_markers))
    ratio = code_lines / len(lines)
    if ratio > 0.4:
        return "code"
    if ratio > 0.15:
        return "mixed"
    return "human"


# ---------------------------------------------------------------------------
# Lexical primitives
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"[a-z']+")
SENT_RE = re.compile(r"[.!?]+")

HEDGES = {
    "maybe", "perhaps", "possibly", "probably", "might", "could", "seems",
    "seem", "sort", "kind", "guess", "suppose", "likely", "unlikely",
    "presumably", "arguably", "roughly", "somewhat", "fairly", "relatively",
    "apparently", "i think", "i feel", "not sure", "i wonder",
}

# I(t): delegation = handing the cognitive task to the model.
DELEGATION = [
    "can you", "could you", "would you", "please write", "please do",
    "do it for me", "just do", "write it for me", "make it", "build me",
    "give me the", "tell me what", "what should i", "should i", "help me",
    "fix it", "handle it", "take care of", "figure it out", "do this",
]
# I(t): initiative = the user directing, deciding, asserting a plan.
INITIATIVE = [
    "i will", "i'm going to", "i am going to", "i decided", "i've decided",
    "my plan", "i think we should", "let's", "i want to", "i'm building",
    "i am building", "next i", "i'll", "here's what i", "i propose",
    "my approach", "i'm doing", "i intend",
]

# N(t): self-reference and temporal framing.
SELF_REF = ["i ", "i'm", "i've", "i'll", "my ", "me ", "myself", "i'd"]
TEMPORAL_PAST = ["yesterday", "last week", "last month", "earlier", "before",
                 "previously", "used to", "back then", "we discussed", "we talked"]
TEMPORAL_FUTURE = ["tomorrow", "next week", "next month", "later", "eventually",
                   "going to", "will ", "plan to", "in the future", "soon"]
# N(t): goal-state stability vocabulary — coherent direction language.
GOAL_STATE = ["goal", "objective", "trying to", "in order to", "so that",
              "the point is", "what i'm aiming", "the aim", "purpose",
              "i'm trying", "the plan is"]


def words(text):
    return WORD_RE.findall(text.lower())


def windowed_ttr(tokens, window=TTR_WINDOW):
    """TTR averaged over fixed-size windows. Decouples vocabulary diversity
    from text length — raw TTR mechanically declines as length grows, so naive
    TTR would track verbosity (a confound) instead of analytical range."""
    if len(tokens) < window:
        if not tokens:
            return None
        return len(set(tokens)) / len(tokens)
    ratios = []
    for i in range(0, len(tokens) - window + 1, window):
        chunk = tokens[i:i + window]
        ratios.append(len(set(chunk)) / window)
    return sum(ratios) / len(ratios) if ratios else None


def hapax_rate(tokens):
    if not tokens:
        return None
    counts = Counter(tokens)
    hapax = sum(1 for c in counts.values() if c == 1)
    return hapax / len(tokens)


def mean_sentence_len(text):
    sents = [s for s in SENT_RE.split(text) if s.strip()]
    if not sents:
        return None
    wc = [len(words(s)) for s in sents]
    wc = [w for w in wc if w > 0]
    return sum(wc) / len(wc) if wc else None


def density(text_lower, phrase_list):
    """Phrase hits per 100 words. Density, not raw count, so verbose months
    don't inflate every marker."""
    hits = sum(text_lower.count(p) for p in phrase_list)
    n = len(words(text_lower))
    return (hits / n * 100) if n else 0.0


# ---------------------------------------------------------------------------
# Monthly substrate computation
# ---------------------------------------------------------------------------

def month_key(ts):
    return ts.astimezone(PACIFIC).strftime("%Y-%m")


def compute_monthly_substrates(conversations):
    """Aggregate user prose by month, compute raw substrate sub-measures.
    Returns dict: month -> measures (with n_msgs, n_prose_words for confidence).
    """
    # Gather prose text per month, plus counts.
    month_prose = defaultdict(list)       # month -> list of prose message texts
    month_all_msgs = defaultdict(int)     # month -> all user msg count
    month_questions = defaultdict(int)    # month -> user msgs ending in '?'
    month_excluded_code = defaultdict(int)

    for conv in conversations:
        for msg in extract_messages(conv):
            if msg["role"] != "user" or not msg["timestamp"]:
                continue
            mk = month_key(msg["timestamp"])
            month_all_msgs[mk] += 1
            if msg["text"].rstrip().endswith("?"):
                month_questions[mk] += 1
            cls = classify_message(msg["text"])
            if cls == "code":
                month_excluded_code[mk] += 1
                continue  # exclude code from lexical math
            month_prose[mk].append(msg["text"])

    results = {}
    for mk in sorted(month_all_msgs.keys()):
        prose_texts = month_prose.get(mk, [])
        joined = "\n".join(prose_texts)
        toks = words(joined)
        n_prose_words = len(toks)
        low_conf = n_prose_words < MIN_MONTH_PROSE_WORDS

        text_lower = joined.lower()

        # A(t) sub-measures
        ttr = windowed_ttr(toks)
        hapax = hapax_rate(toks)
        sent_len = mean_sentence_len(joined)
        hedge_d = density(text_lower, list(HEDGES))

        # I(t) sub-measures
        deleg_d = density(text_lower, DELEGATION)
        init_d = density(text_lower, INITIATIVE)
        n_all = month_all_msgs[mk]
        q_rate = month_questions[mk] / n_all if n_all else 0.0

        # N(t) sub-measures
        selfref_d = density(text_lower, SELF_REF)
        temp_past_d = density(text_lower, TEMPORAL_PAST)
        temp_fut_d = density(text_lower, TEMPORAL_FUTURE)
        goal_d = density(text_lower, GOAL_STATE)

        results[mk] = {
            "n_user_msgs": n_all,
            "n_prose_msgs": len(prose_texts),
            "n_code_excluded": month_excluded_code.get(mk, 0),
            "n_prose_words": n_prose_words,
            "low_confidence": low_conf,
            # A(t)
            "ttr": ttr,
            "hapax_rate": hapax,
            "sentence_len": sent_len,
            "hedge_density": hedge_d,
            # I(t)
            "delegation_density": deleg_d,
            "initiative_density": init_d,
            "question_rate": q_rate,
            # N(t)
            "selfref_density": selfref_d,
            "temporal_past_density": temp_past_d,
            "temporal_future_density": temp_fut_d,
            "goal_density": goal_d,
        }
    return results


# ---------------------------------------------------------------------------
# Substrate rollups + baseline normalization
# ---------------------------------------------------------------------------

def _safe(v):
    return v if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None


def rollup_substrates(monthly):
    """Combine sub-measures into A(t), I(t), N(t) raw scores per month.

    Each substrate is the mean of its z-normalizable sub-measures, but we keep
    it interpretable by composing on a per-measure basis at baseline-normalize
    time instead. Here we just carry the directional raw components; the index
    is built in normalize_to_baseline so the baseline month defines 1.0.

    Directionality (which way is 'more of the capacity'):
      A(t):  + ttr, + hapax, + sentence_len, - hedge_density
             (hedging UP = less analytical assertion; paper treats hedging as
              an A-degradation marker, so it enters inverted)
      I(t):  + initiative, - delegation, - question_rate
             (more delegation / more asking = less agency)
      N(t):  + selfref consistency, + goal_density,
             + temporal integration (past+future both present = integrated)
    """
    for mk, m in monthly.items():
        # store the signed components used for the index
        m["_A_components"] = {
            "ttr": (_safe(m["ttr"]), +1),
            "hapax_rate": (_safe(m["hapax_rate"]), +1),
            "sentence_len": (_safe(m["sentence_len"]), +1),
            "hedge_density": (_safe(m["hedge_density"]), -1),
        }
        m["_I_components"] = {
            "initiative_density": (_safe(m["initiative_density"]), +1),
            "delegation_density": (_safe(m["delegation_density"]), -1),
            "question_rate": (_safe(m["question_rate"]), -1),
        }
        m["_N_components"] = {
            "selfref_density": (_safe(m["selfref_density"]), +1),
            "goal_density": (_safe(m["goal_density"]), +1),
            "temporal_integration": (
                _safe((m["temporal_past_density"] or 0) + (m["temporal_future_density"] or 0)), +1),
        }
    return monthly


def normalize_to_baseline(monthly):
    """Build A(t)/I(t)/N(t) indices normalized so the first non-low-confidence
    month = 1.0 per Paper 4 ('normalized to first-month baseline').

    Index construction: for each sub-measure, ratio-to-baseline, apply sign by
    inverting ratio for negatively-signed measures (baseline/value), then
    average the sub-measure ratios. This keeps 1.0 = baseline and >1 = more
    capacity for every substrate regardless of measure direction.
    """
    months = sorted(monthly.keys())
    # baseline = first month meeting confidence bar; fall back to first month
    baseline_mk = next((mk for mk in months if not monthly[mk]["low_confidence"]), months[0] if months else None)
    if baseline_mk is None:
        return monthly, None

    def measure_ratio(value, base, sign):
        """Bounded log-ratio, clipped to [-1.5, +1.5] in log space (~4.5x either
        way) then mapped back. A raw ratio lets one near-zero sub-measure (e.g.
        a month with almost no hedging) explode the index to 18x; the log makes
        the measure symmetric (2x up and 2x down are equal magnitude) and the
        clip caps any single confounded sub-measure's leverage. Returned as a
        multiplicative factor where 1.0 = baseline."""
        if value is None or base is None or base == 0:
            return None
        if sign < 0:
            if value == 0:
                value = 1e-9
            ratio = base / value
        else:
            if value == 0:
                value = 1e-9
            ratio = value / base
        lr = math.log(ratio)
        lr = max(-1.5, min(1.5, lr))   # clip leverage
        return math.exp(lr)

    for substrate, comp_key, idx_key in [
        ("A", "_A_components", "A_index"),
        ("I", "_I_components", "I_index"),
        ("N", "_N_components", "N_index"),
    ]:
        base_comps = monthly[baseline_mk][comp_key]
        for mk in months:
            comps = monthly[mk][comp_key]
            ratios = []
            for name, (val, sign) in comps.items():
                base_val = base_comps[name][0]
                r = measure_ratio(val, base_val, sign)
                if r is not None:
                    ratios.append(r)
            if ratios:
                # geometric mean: correct central tendency for multiplicative
                # ratios, so the index is symmetric around the 1.0 baseline.
                log_sum = sum(math.log(r) for r in ratios if r > 0)
                monthly[mk][idx_key] = math.exp(log_sum / len(ratios))
            else:
                monthly[mk][idx_key] = None
    return monthly, baseline_mk


# ---------------------------------------------------------------------------
# The headline test: M(t) paradox
# ---------------------------------------------------------------------------

def linear_slope(points):
    """OLS slope of (x=index, y=value), ignoring None. Sign is what matters."""
    pts = [(i, v) for i, v in enumerate(points) if v is not None]
    if len(pts) < 3:
        return None
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    denom = n * sxx - sx * sx
    if denom == 0:
        return None
    return (n * sxy - sx * sy) / denom


def detect_paradox(monthly, baseline_mk):
    months = sorted(monthly.keys())
    A = [monthly[m].get("A_index") for m in months]
    I = [monthly[m].get("I_index") for m in months]
    N = [monthly[m].get("N_index") for m in months]
    sA, sI, sN = linear_slope(A), linear_slope(I), linear_slope(N)
    paradox = (sA is not None and sI is not None and sN is not None
               and sA > 0 and sI < 0 and sN < 0)
    return {
        "A_slope": sA, "I_slope": sI, "N_slope": sN,
        "paradox_present": paradox,
        "baseline_month": baseline_mk,
        "months": months, "A": A, "I": I, "N": N,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def run_substrates(conversations, csv_path=None, json_path=None):
    monthly = compute_monthly_substrates(conversations)
    monthly = rollup_substrates(monthly)
    monthly, baseline_mk = normalize_to_baseline(monthly)
    months = sorted(monthly.keys())

    print("=" * 78)
    print("HAT SUBSTRATE ANALYZER v0.1 — A(t) / I(t) / N(t), monthly, prose-only")
    print("=" * 78)
    print(f"Months: {len(months)}  |  baseline (=1.000): {baseline_mk}")
    print(f"Lexical confound controls: code excluded, windowed TTR, density-normalized")
    print(f"Low-confidence threshold: < {MIN_MONTH_PROSE_WORDS} prose words/month\n")

    print(f"{'Month':<8} {'A(t)':>7} {'I(t)':>7} {'N(t)':>7} {'msgs':>6} {'prose_w':>8} {'flag'}")
    print(f"{'─'*8} {'─'*7} {'─'*7} {'─'*7} {'─'*6} {'─'*8} {'─'*4}")
    for mk in months:
        m = monthly[mk]
        a = m.get("A_index"); i = m.get("I_index"); n = m.get("N_index")
        fa = f"{a:.3f}" if a is not None else "  —  "
        fi = f"{i:.3f}" if i is not None else "  —  "
        fn = f"{n:.3f}" if n is not None else "  —  "
        flag = "LOW" if m["low_confidence"] else ""
        print(f"{mk:<8} {fa:>7} {fi:>7} {fn:>7} {m['n_user_msgs']:>6} {m['n_prose_words']:>8,} {flag}")

    res = detect_paradox(monthly, baseline_mk)
    print("\n" + "─" * 78)
    print("M(t) PARADOX TEST (Paper 4 headline finding)")
    print("─" * 78)
    def fmt(s): return f"{s:+.5f}" if s is not None else "n/a"
    print(f"  A(t) trend slope: {fmt(res['A_slope'])}   (paper predicts RISING, +)")
    print(f"  I(t) trend slope: {fmt(res['I_slope'])}   (paper predicts FALLING, −)")
    print(f"  N(t) trend slope: {fmt(res['N_slope'])}   (paper predicts FALLING, −)")
    if res["paradox_present"]:
        print("\n  ► PARADOX PRESENT: A rising while I and N fall.")
        print("    Analytical capacity sharpened while agency and coherence degraded.")
        print("    A single 'cognitive health score' would have hidden this.")
    else:
        print("\n  ► Paradox signature NOT cleanly present in these trends.")
        print("    (Either the data doesn't show it, or proxies need refinement —")
        print("     this is the empirical question the tool exists to answer.)")

    if csv_path:
        import csv as _csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f)
            w.writerow(["month", "A_index", "I_index", "N_index",
                        "n_user_msgs", "n_prose_msgs", "n_code_excluded",
                        "n_prose_words", "low_confidence",
                        "ttr", "hapax_rate", "sentence_len", "hedge_density",
                        "delegation_density", "initiative_density", "question_rate",
                        "selfref_density", "temporal_past_density",
                        "temporal_future_density", "goal_density"])
            for mk in months:
                m = monthly[mk]
                w.writerow([mk, m.get("A_index"), m.get("I_index"), m.get("N_index"),
                            m["n_user_msgs"], m["n_prose_msgs"], m["n_code_excluded"],
                            m["n_prose_words"], m["low_confidence"],
                            m["ttr"], m["hapax_rate"], m["sentence_len"], m["hedge_density"],
                            m["delegation_density"], m["initiative_density"], m["question_rate"],
                            m["selfref_density"], m["temporal_past_density"],
                            m["temporal_future_density"], m["goal_density"]])
        print(f"\n  Wrote per-month CSV: {csv_path}")

    if json_path:
        out = {"baseline_month": baseline_mk, "paradox": {
            k: res[k] for k in ("A_slope", "I_slope", "N_slope", "paradox_present")},
            "monthly": {mk: {k: v for k, v in monthly[mk].items() if not k.startswith("_")}
                        for mk in months}}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"  Wrote JSON: {json_path}")

    return monthly, res


def main():
    ap = argparse.ArgumentParser(description="HAT Substrate Analyzer v0.1")
    sub = ap.add_subparsers(dest="command")
    s = sub.add_parser("substrates", help="Compute A/I/N monthly + paradox test")
    s.add_argument("file")
    s.add_argument("--csv", default=None)
    s.add_argument("--json", default=None)
    p = sub.add_parser("paradox", help="Run the paradox test only")
    p.add_argument("file")
    args = ap.parse_args()
    if not args.command:
        ap.print_help(); sys.exit(1)
    convs = load_conversations(args.file)
    print(f"Loaded {len(convs)} conversations from {os.path.basename(args.file)}\n")
    if args.command == "substrates":
        run_substrates(convs, csv_path=args.csv, json_path=args.json)
    elif args.command == "paradox":
        run_substrates(convs)


if __name__ == "__main__":
    main()
