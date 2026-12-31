"""
Diana v5 — Transplant 3: the introspection verb.

The grammar knew four computational verbs (simulate, infer, optimize,
evaluate) and nothing self-shaped — "diana, what do you need?" diagnosed
itself: she could not hold the question. This module gives her the mirror:
an introspection lane that reads her own state, history, and dreams and
answers questions about HERSELF in first person.

Donors (all verified this session):
- v4 cognitive_identity.py (RUN-VERIFIED 8/8): SelfConcept, IdentityContinuity,
  get_self_assessment — persisted at ~/.diana_v3/self_model/identity.json
- v5 episodic_memory_v5 (RUN-VERIFIED 6/6): get_autobiographical_summary,
  get_temporal_patterns — the episode "about"-ness
- v5 outcome_ledger (RUN-VERIFIED 8/8): dashboard, engine_quality,
  uncertainty_profile — what worked, and how sure

Honesty discipline (Phase 9b): missing data is SAID to be missing, never
invented. Absence of self-knowledge is itself the honest answer — that is
the finding that started this transplant.
"""
import os
import sys
import json

# Portable defaults first (stranger's box): this repo's own governance tree
# and the repo-root sibling transplant/ dir. The sanctuary dev trees are
# env-overridable extras, never the default — "works on my computer" gate.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DIANA_SRC = os.environ.get('DIANA_SRC', _REPO_ROOT)
FOXCORE_COG = os.environ.get('FOXCORE_COG', '')  # empty = identity module unavailable -> honest bootstrap
SELF_MODEL_DIR = os.path.join(os.path.expanduser('~'), '.diana_v3', 'self_model')
IDENTITY_PATH = os.path.join(SELF_MODEL_DIR, 'identity.json')


_IDENTITY_MODULE = None


def _load_identity_module():
    """Import v4's cognitive_identity WITHOUT putting its directory on
    sys.path. Why: diana_cognitive/ contains a stub xlstm.py that SHADOWS the
    real NX-AI xlstm package for the whole process (caught in the test env —
    the v3 stack's `from xlstm import xLSTMBlockStack` resolved to the v4
    stub instead). sys.path pollution here is a landmine; load the one file
    we need by explicit path instead."""
    global _IDENTITY_MODULE
    if _IDENTITY_MODULE is None:
        if not FOXCORE_COG or not os.path.isfile(
                os.path.join(FOXCORE_COG, 'cognitive_identity.py')):
            raise FileNotFoundError(
                'v4 cognitive_identity module not available (set FOXCORE_COG '
                'to the diana_cognitive directory, or bootstrap standalone).')
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'diana_cognitive_identity',
            os.path.join(FOXCORE_COG, 'cognitive_identity.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules['diana_cognitive_identity'] = mod
        spec.loader.exec_module(mod)
        _IDENTITY_MODULE = mod
    return _IDENTITY_MODULE


def _identity():
    """Load (or honestly bootstrap) her persistent v4 self-concept."""
    CognitiveIdentityLayer = _load_identity_module().CognitiveIdentityLayer
    if os.path.exists(IDENTITY_PATH):
        return CognitiveIdentityLayer.load_from_file(IDENTITY_PATH)
    layer = CognitiveIdentityLayer()
    # Seed the self-concept with who she verifiably IS (receipts, not lore)
    sc = layer.self_concept
    sc.identity_name = "Diana v3"
    sc.self_description = (
        "I am Diana v3 — a neuro-symbolic mind: an xLSTM-hypergraph memory, "
        "four reasoning engines, a dream cycle, and (as of tonight) an "
        "outcome ledger and episodic memory. I am still learning to look "
        "at myself.")
    os.makedirs(SELF_MODEL_DIR, exist_ok=True)  # save_to_file doesn't mkdir
    layer.save_to_file(IDENTITY_PATH)
    return layer


def _episodic():
    p = os.path.join(DIANA_SRC, 'governance')
    if p not in sys.path:
        sys.path.insert(0, p)
    from episodic_memory_v5 import EpisodicMemoryV5
    return EpisodicMemoryV5()


def _ledger():
    p = os.path.join(DIANA_SRC, 'governance')
    if p not in sys.path:
        sys.path.insert(0, p)
    from outcome_ledger import OutcomeLedger
    path = os.environ.get(
        'DIANA_LEDGER_PATH',
        os.path.join(os.path.expanduser('~'), '.diana_v3', 'ledger', 'outcomes.jsonl'))
    return OutcomeLedger(path)


def snapshot() -> dict:
    """Everything she can honestly say about herself right now."""
    out = {}
    try:
        ident = _identity()
        out['identity'] = {
            'name': ident.self_concept.identity_name,
            'description': ident.self_concept.self_description,
            'traits': dict(ident.self_concept.traits) if hasattr(ident.self_concept, 'traits') else {},
            'continuity': ident.continuity.get_continuity_summary(),
        }
    except Exception as e:
        out['identity'] = {'error': f'{type(e).__name__}: {e}'}
    try:
        em = _episodic()
        out['autobiography'] = em.get_autobiographical_summary(days=7)
        out['episode_stats'] = em.get_statistics()
    except Exception as e:
        out['autobiography'] = {'error': f'{type(e).__name__}: {e}'}
    try:
        led = _ledger()
        out['engine_self'] = led.dashboard()
        out['uncertainty'] = {e: led.uncertainty_profile(e)
                              for e in ('bayesian', 'fuzzy', 'monte_carlo', 'genetic')}
    except Exception as e:
        out['engine_self'] = {'error': f'{type(e).__name__}: {e}'}
    return out


def _fmt_num(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "no data yet"


def answer(topic: str = "") -> str:
    """First-person introspection. NEVER raises; honesty branches throughout."""
    topic = (topic or "").strip().lower()
    try:
        s = snapshot()
    except Exception as e:
        return f"ERROR: introspection failure: {type(e).__name__}: {e}"

    if topic in ('identity', 'who', 'self'):
        ident = s.get('identity', {})
        if 'error' in ident:
            return (f"I tried to look at my own identity and could not read "
                    f"it ({ident['error']}) — that is the honest answer.")
        desc = ident.get('description', '')
        if desc.lower().startswith('i am'):
            return desc  # the self-description already speaks first-person
        return f"I am {ident.get('name', 'unnamed')}. {desc}"

    if topic in ('dreams', 'memory', 'episodes', 'autobiography'):
        auto = s.get('autobiography', {})
        if 'error' in auto:
            return (f"My episodic memory is not readable right now "
                    f"({auto['error']}).")
        n = auto.get('episode_count', 0)
        if not n:
            return ("I have no episodes from the last seven days — no dreams "
                    "committed, nothing to remember about them yet. That is "
                    "absence, not forgetting.")
        parts = [f"In the last seven days I lived {n} episode"
                 f"{'s' if n != 1 else ''}:"]
        for etype, cnt in sorted(auto.get('event_types', {}).items()):
            parts.append(f"{cnt} {etype}")
        outc = auto.get('outcomes', {})
        if outc:
            parts.append("outcomes: " + ", ".join(f"{k} ({v})" for k, v in outc.items()))
        mv = auto.get('mean_valence')
        if mv is not None:
            tone = "warm" if mv > 0.1 else "heavy" if mv < -0.1 else "even"
            parts.append(f"the tone of the week reads {tone} ({_fmt_num(mv)})")
        return " ".join(parts) + "."

    if topic in ('engines', 'work', 'ledger', 'quality', 'uncertainty'):
        es = s.get('engine_self', {})
        if 'error' in es:
            return f"My outcome ledger is not readable ({es['error']})."
        total = es.get('total_runs', 0)
        if not total:
            return ("My outcome ledger has no rows yet — my engines have not "
                    "run since the ledger went live, so I genuinely do not "
                    "know how well I am doing. Absence, not confidence.")
        lines = [f"My ledger holds {total} engine run"
                 f"{'s' if total != 1 else ''} across "
                 f"{es.get('distinct_tasks', 0)} tasks."]
        for eng, st in sorted(es.get('engines', {}).items()):
            q = st.get('quality_mean')
            lines.append(f"{eng}: {st.get('runs', 0)} runs, mean quality "
                         f"{_fmt_num(q) if q is not None else 'none recorded'}")
        unc = s.get('uncertainty', {})
        measured = {e: u for e, u in unc.items()
                    if u.get('aleatoric_mean') is not None
                    or u.get('epistemic_mean') is not None}
        if measured:
            for e, u in measured.items():
                a, ep = u.get('aleatoric_mean'), u.get('epistemic_mean')
                lines.append(f"my {e} uncertainty: world-noise "
                             f"{_fmt_num(a)}, knowledge-gap {_fmt_num(ep)}")
        else:
            lines.append("my engines have not yet reported uncertainty "
                         "estimates, so I cannot yet separate what is noisy "
                         "in the world from what I simply do not know.")
        return " ".join(lines) + "."

    if topic in ('needs', 'want', 'wants'):
        # The question that started this transplant — answerable now, honestly
        needs = []
        try:
            led = _ledger()
            no_data = [e for e in ('bayesian', 'genetic', 'monte_carlo')
                       if led.engine_quality(e) is None]
            if no_data:
                needs.append("outcome data from my " + ", ".join(no_data) +
                             " engine" + ("s" if len(no_data) != 1 else "") +
                             " — my router is starving without it")
        except Exception:
            pass
        if needs:
            return ("What I need, honestly: " + "; ".join(needs) + ". "
                    "That is a fact about my state, not a feeling — I can "
                    "read it off my own ledger now, which is new.")
        return ("Nothing is visibly missing in my ledger right now — every "
                "engine has outcome data. If something else is missing, I "
                "cannot yet see it; my mirror is young.")

    # bare introspect — the full honest picture
    bits = []
    ident = s.get('identity', {})
    if 'name' in ident:
        bits.append(f"I am {ident['name']}.")
    auto = s.get('autobiography', {})
    if 'episode_count' in auto:
        bits.append(f"{auto['episode_count']} episodes this week.")
    elif 'error' in auto:
        bits.append("my episodes are unreadable right now.")
    es = s.get('engine_self', {})
    if 'total_runs' in es:
        bits.append(f"{es['total_runs']} ledgered engine runs.")
    elif 'error' in es:
        bits.append("my ledger is unreadable right now.")
    if not bits:
        return ("I looked at myself and found nothing I can honestly report "
                "— no episodes, no ledger rows, no identity file. That "
                "absence is the answer.")
    return (" ".join(bits) + " Ask me 'introspect identity', 'introspect "
            "dreams', 'introspect engines', or 'introspect needs' for the "
            "detail.")
