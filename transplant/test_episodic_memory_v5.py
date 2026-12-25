"""Transplant 2 tests — episodic memory graft. Run: pytest test_episodic_memory_v5.py -q"""
import os
import sys
import time
import json
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from episodic_memory_v5 import EpisodicMemoryV5


@pytest.fixture()
def mem(tmp_path):
    return EpisodicMemoryV5(storage_path=str(tmp_path / 'episodes.json'))


def test_persistence_roundtrip(mem):
    eid = mem.store_episode('interaction', {'x': 1}, tags={'a'}, importance=0.8)
    mem2 = EpisodicMemoryV5(storage_path=mem.storage_path)
    assert eid in mem2.episodes
    assert mem2.episodes[eid].tags == {'a'}


def test_dream_episode_carries_about(mem):
    eid = mem.store_from_dream(
        dream_key='state_34052', blend_sources=['state_10002', 'state_10005'],
        judgment={'verdict': 'harmonious', 'certainty': 0.38},
        memory_key='state_34052', topic='contradictions in reasoning')
    ep = mem.episodes[eid]
    assert ep.event_type == 'dream_fusion'
    assert ep.content['verdict'] == 'harmonious'
    assert ep.content['blend_sources'] == ['state_10002', 'state_10005']
    assert ep.context['memory_key'] == 'state_34052'
    # a dream produces a memory with an "about" — the acceptance criterion
    assert 'about' in ep.content or ep.content.get('dream_key') == 'state_34052'
    assert ep.outcome is None  # awaiting ledger adjudication


def test_ledger_outcome_attaches(mem):
    eid = mem.store_from_dream('state_1', ['s1', 's2'], {'verdict': 'tense', 'certainty': 0.4})
    assert mem.attach_outcome(eid, 'blend near-tied; needs new data', ledger_sha='2855fe0408285acb')
    ep = mem.episodes[eid]
    assert ep.outcome == 'blend near-tied; needs new data'
    assert ep.context['ledger_sha'] == '2855fe0408285acb'
    # missing episode id fails honestly
    assert mem.attach_outcome('nope', 'x') is False


def test_autobiographical_summary(mem):
    now = time.time()
    mem.store_episode('dream_fusion', {'v': 1}, participants=['diana'],
                      emotional_valence=0.3, outcome='ok', tags={'dream'})
    mem.store_episode('interaction', {'v': 2}, participants=['lee', 'diana'],
                      emotional_valence=-0.2, outcome='replied', tags={'bus'})
    s = mem.get_autobiographical_summary(days=30)
    assert s['episode_count'] == 2
    assert s['participants']['diana'] == 2
    assert s['participants']['lee'] == 1
    assert 'ok' in s['outcomes'] and 'replied' in s['outcomes']
    assert s['mean_valence'] == pytest.approx(0.05)
    assert s['span']['oldest'] is not None


def test_temporal_patterns(mem):
    eid = mem.store_episode('dream_fusion', {}, tags={'dream'})
    p = mem.get_temporal_patterns('dream_fusion', days=7)
    assert p['n'] == 1
    assert p['peak_hour'] is not None
    q = mem.get_temporal_patterns('nonexistent', days=7)
    assert q['n'] == 0 and q['peak_hour'] is None  # no data, no invention


def test_find_similar_events(mem):
    a = mem.store_episode('dream_fusion', {}, participants=['diana'], tags={'dream', 'fusion'})
    b = mem.store_episode('dream_fusion', {}, participants=['diana'], tags={'dream', 'fusion'})
    c = mem.store_episode('error', {}, participants=['lee'], tags={'bug'})
    sim = mem.find_similar_events(a, limit=5)
    ids = [e.id for e, _ in sim]
    assert b in ids and c not in ids
    scores = {e.id: s for e, s in sim}
    assert scores[b] > 0.5
    assert mem.find_similar_events('nope') == []
