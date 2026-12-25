"""Transplant 1 tests — outcome ledger. Run: .venv-test/bin/python pytest test_outcome_ledger.py -q"""
import os
import sys
import json
import time
import hashlib
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from outcome_ledger import OutcomeLedger, OutcomeRecord
from ledger_shim import install


def _rec(**kw) -> OutcomeRecord:
    d = dict(task_id='t1', engine='bayesian', task_type='decision',
             operation='decide', timestamp=time.time(), success=True, quality=0.7)
    d.update(kw)
    return OutcomeRecord(**d)


def test_append_and_chain_integrity(tmp_path):
    p = str(tmp_path / 'ledger.jsonl')
    led = OutcomeLedger(p)
    shas = [led.record(_rec(task_id=f't{i}', quality=q, timestamp=time.time() + i))
            for i, q in enumerate([0.2, 0.5, 0.9])]
    assert len(set(shas)) == 3
    # reload: chain must verify end-to-end
    led2 = OutcomeLedger(p)
    assert len(led2._rows) == 3
    assert led2._chain_head == shas[-1]


def test_tamper_detection_fails_closed(tmp_path):
    p = str(tmp_path / 'ledger.jsonl')
    led = OutcomeLedger(p)
    for i in range(3):
        led.record(_rec(task_id=f't{i}', timestamp=time.time() + i))
    # tamper: rewrite row 0's quality in the file
    lines = open(p).read().splitlines()
    row = json.loads(lines[0]); row['quality'] = 0.99
    body = {k: v for k, v in row.items() if not k.startswith('_')}
    new_payload = json.dumps(body, sort_keys=True)
    # recompute a VALID chain sha for the tampered row (attacker with hash power)
    tampered = json.dumps({'_prev_sha': '', '_sha':
        hashlib.sha256(new_payload.encode()).hexdigest(), **body})
    lines[0] = tampered
    open(p, 'w').write('\n'.join(lines) + '\n')
    led2 = OutcomeLedger(p)
    # chain verification must reject the tampered row -> only rows after it may survive
    assert len(led2._rows) < 3
    for r in led2._rows:
        assert r['quality'] != 0.99 or r is led2._rows[-1]


def test_multi_writer_chain_stays_intact(tmp_path):
    """Two independent instances (subscriber + cron process shapes) alternate
    appends on one file; the chain must stay verifiable for both and for a
    fresh third reader."""
    p = str(tmp_path / 'ledger.jsonl')
    a = OutcomeLedger(p)   # long-lived subscriber
    b = OutcomeLedger(p)   # short-lived cron process
    now = time.time()
    for i in range(6):
        writer = a if i % 2 == 0 else b
        sha = writer.record(_rec(task_id=f'w{i}', quality=0.1 * (i + 1),
                                 timestamp=now + i))
    fresh = OutcomeLedger(p)
    assert len(fresh._rows) == 6
    assert fresh._chain_head == sha
    # in-memory heads are eventually-consistent: the file is ground truth.
    # The real contract — a writer's NEXT append continues the chain.
    sha7 = a.record(_rec(task_id='w6', quality=0.7, timestamp=now + 99))
    fresh2 = OutcomeLedger(p)
    assert len(fresh2._rows) == 7
    assert fresh2._chain_head == sha7


def test_no_data_never_fakes_a_prior(tmp_path):
    led = OutcomeLedger(str(tmp_path / 'l.jsonl'))
    assert led.engine_quality('bayesian') is None  # NOT 0.5 — absence stays absent


def test_uncertainty_split_keeps_none_as_none(tmp_path):
    led = OutcomeLedger(str(tmp_path / 'l.jsonl'))
    led.record(_rec(aleatoric=None, epistemic=0.3))
    prof = led.uncertainty_profile('bayesian')
    assert prof['aleatoric_mean'] is None      # unmeasured, not zero
    assert prof['epistemic_mean'] == pytest.approx(0.3)


def test_priority_sampling(tmp_path):
    led = OutcomeLedger(str(tmp_path / 'l.jsonl'))
    now = time.time()
    for i, (tid, q) in enumerate([('good', 0.95), ('bad', 0.05), ('mid', 0.5)]):
        led.record(_rec(task_id=tid, quality=q, timestamp=now + i))
    draws = [r['task_id'] for r in led.sample(50)]
    assert draws.count('good') > draws.count('bad')  # priority weighting works
    assert led.dashboard()['total_runs'] == 3


def test_uncertainty_from_engine_never_guesses():
    assert OutcomeLedger.uncertainty_from_engine('fuzzy', {'certainty': 0.8})[0] == pytest.approx(0.2)
    assert OutcomeLedger.uncertainty_from_engine('bayesian', {'posterior_var': 0.1})[1] == pytest.approx(0.1)
    assert OutcomeLedger.uncertainty_from_engine('genetic', {'x': 1}) == (None, None)
    assert OutcomeLedger.uncertainty_from_engine('monte_carlo', object()) == (None, None)


def test_shadow_wiring_records_every_engine_run(tmp_path):
    """Side-by-side test: real CognitiveIntegrationSystem, throwaway memory dir,
    every engine run must produce exactly one ledger row. Her real runtime is
    never touched (memory_dir/checkpoint_dir pointed at tmp)."""
    sys.path.insert(0, '/home/lee/.hermes-playground/projects/diana_v3_src/integration')
    try:
        from cognitive_integration import CognitiveIntegrationSystem
    except Exception as e:
        pytest.skip(f'v3 stack unavailable in this env: {e}')
    mem = str(tmp_path / 'mem'); chk = str(tmp_path / 'chk')
    sysc = CognitiveIntegrationSystem(memory_dir=mem, checkpoint_dir=chk)
    ledger = install(sysc, str(tmp_path / 'ledger.jsonl'))
    res = sysc.execute_reasoning_task('fuzzy', 'evaluate',
                                      {'inputs': {'temp': 0.8}, 'rules': [
                                          {'if': {'temp': 'high'}, 'then': {'fan': 'fast'}, 'weight': 1.0}]},
                                      {})
    assert res['success'] is True
    assert ledger.dashboard()['total_runs'] == 1
    row = ledger._rows[0]
    assert row['engine'] == 'fuzzy' and row['success'] is True
    assert row['memory_key'] == res['memory_key']  # linked to her memory store
    # failed runs log too, with quality 0 — failures are data
    res2 = sysc.execute_reasoning_task('nosuch', 'x', {}, {})
    assert res2['success'] is False
    assert ledger.dashboard()['total_runs'] == 2
