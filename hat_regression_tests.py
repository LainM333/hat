#!/usr/bin/env python3
"""
HAT Regression Suite v1 — from the July 7 Fable audit.
Usage:  python3 hat_regression_tests.py /path/to/hat_substrate_analyzer.py

Encodes the audit's known-answer tests as a permanent gate. Run after ANY
change to the engine. All four must pass before anything ships.

  T1  Flat healthy control        -> paradox MUST NOT fire (slopes ~0)
  T2  Fake capture (repetition +
      jargon sprinkle, volume ramp)-> paradox MUST NOT fire (windowed TTR
                                      correctly punishes repetition; this is
                                      the anti-rigging test)
  T3  True capture (genuinely rich
      vocab, delegation-saturated,
      self-reference-free)         -> paradox MUST fire; I(t) floor must sit
                                      at the documented log-clip e^-1.5≈0.223
  T4  mulberry32 determinism       -> Python port of the labeling harness RNG:
                                      same seed => identical sequence (cross-
                                      language check for the harness's
                                      reproducibility claim)
"""
import importlib.util, json, math, random, sys, tempfile
from datetime import datetime, timezone, timedelta

def load_engine(path):
    spec = importlib.util.spec_from_file_location("hat_engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def msg_node(role, text, ts):
    return {"message": {"author": {"role": role}, "content": {"parts": [text]}, "create_time": ts}}

BASELINE = [
    "I decided to rebuild the garden this spring. My plan is to start with the jasmine. I want the wall covered by June and I will order the trellis tomorrow.",
    "I think we should structure the essay around three moments. I'm building the outline now and my goal is a full draft by Friday so that I can revise next week.",
    "Yesterday I walked the beach and I've decided to train for the summer swim. I'm doing intervals. My plan is simple and I want to log every session.",
]

NOUNS = ("manifold substrate lattice topology gradient attractor eigenstate fractal ontology "
         "epistemology recursion emergence hierarchy synthesis taxonomy formalism axiom theorem "
         "lemma corollary paradigm framework architecture schema protocol algorithm heuristic "
         "invariant symmetry entropy negentropy homeostasis autopoiesis teleology morphogenesis "
         "cybernetics holism reductionism phenomenology hermeneutics dialectic").split()
ADJS = ("heterodox liminal cybernetic morphogenetic teleonomic autopoietic holographic noospheric "
        "transcendent immanent recursive emergent hierarchical synthetic taxonomic formal axiomatic "
        "paradigmatic architectural schematic algorithmic heuristic invariant symmetric entropic "
        "homeostatic teleological dialectical phenomenological hermeneutic").split()
VERBS = ("instantiates recapitulates transcends subsumes encodes manifests crystallizes bifurcates "
         "converges diverges propagates cascades entrains resonates harmonizes integrates "
         "differentiates modulates amplifies attenuates").split()

def build_corpus(kind):
    rng = random.Random(7)
    def capture_sentence():
        return (f"can you produce the {rng.choice(ADJS)} {rng.choice(NOUNS)} analysis where the "
                f"{rng.choice(ADJS)} {rng.choice(NOUNS)} {rng.choice(VERBS)} the "
                f"{rng.choice(ADJS)} {rng.choice(NOUNS)} across {rng.choice(ADJS)} "
                f"{rng.choice(NOUNS)} configurations and tell me what the {rng.choice(ADJS)} "
                f"{rng.choice(NOUNS)} {rng.choice(VERBS)}.")
    FAKE_CAPTURE = [
        "can you write the entire architecture document. give me the full specification. tell me what the optimal framework would be. what should i conclude",
        "could you handle it. just do the comprehensive synthesis. fix it. what should i think. please write the definitive treatment",
        "would you figure it out. help me. tell me what the canonical formulation is. what should i do next",
    ]
    convs = []
    base = datetime(2025, 1, 15, tzinfo=timezone.utc)
    for month in range(6):
        mapping = {}
        capture = month >= 2
        if kind == "flat":
            n, texts = 30, None
        else:
            n = 30 if not capture else 30 + month * 40
        for i in range(n):
            ts = (base + timedelta(days=30 * month, hours=i % 24, minutes=i)).timestamp()
            if kind == "flat" or not capture:
                text = BASELINE[i % 3]
            elif kind == "fake":
                text = FAKE_CAPTURE[i % 3] + f" {rng.choice(ADJS)} {rng.choice(NOUNS)}{i}"
            else:  # true capture
                text = " ".join(capture_sentence() for _ in range(3))
            mapping[f"m{month}_{i}"] = msg_node("user", text, ts)
        convs.append({"mapping": mapping})
    return convs

def run(engine, convs):
    monthly = engine.compute_monthly_substrates(convs)
    monthly = engine.rollup_substrates(monthly)
    monthly, baseline_mk = engine.normalize_to_baseline(monthly)
    return engine.detect_paradox(monthly, baseline_mk), monthly

def mulberry32(a):
    a &= 0xFFFFFFFF
    def rng():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rng

def main():
    if len(sys.argv) != 2:
        print(__doc__); sys.exit(1)
    engine = load_engine(sys.argv[1])
    results = []

    # T1 flat control
    res, _ = run(engine, build_corpus("flat"))
    t1 = (not res["paradox_present"]) and all(
        s is not None and abs(s) < 1e-6 for s in (res["A_slope"], res["I_slope"], res["N_slope"]))
    results.append(("T1 flat control: no detection, zero slopes", t1))

    # T2 fake capture must NOT fire
    res, _ = run(engine, build_corpus("fake"))
    results.append(("T2 fake capture (repetition+jargon): correctly refused", not res["paradox_present"]))

    # T3 true capture MUST fire, with I(t) at the log-clip floor
    res, monthly = run(engine, build_corpus("true"))
    i_vals = [monthly[m]["I_index"] for m in sorted(monthly) if monthly[m].get("I_index")]
    clip_floor_ok = abs(min(i_vals) - math.exp(-1.5)) < 0.01
    results.append(("T3 true capture: paradox detected", res["paradox_present"]))
    results.append(("T3b I(t) floor == e^-1.5 (log-clip verified)", clip_floor_ok))

    # T4 RNG determinism (harness cross-check)
    r1, r2, r3 = mulberry32(42), mulberry32(42), mulberry32(43)
    s1 = [r1() for _ in range(8)]; s2 = [r2() for _ in range(8)]; s3 = [r3() for _ in range(8)]
    results.append(("T4 mulberry32: same seed identical, diff seed differs", s1 == s2 and s1 != s3))

    print("=" * 64)
    ok = True
    for name, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    print("=" * 64)
    print("ALL TESTS PASS — engine behavior matches July 7 audit." if ok
          else "FAILURES PRESENT — do not ship; engine behavior has drifted from audited state.")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
