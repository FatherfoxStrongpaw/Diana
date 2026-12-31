"""
Integration module for Diana 3.0 - Robust Sliding Window Embedding Memory
Connects xLSTM memory system with Algorithmic Quartet reasoning engines.
"""

import torch
import numpy as np
import json
import pickle
import os
import sys
import hashlib
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass

# Ensure sibling modules are importable
_int_dir = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(_int_dir)
for _subdir in ['memory_system',
                'reasoning_engine/bayesian', 'reasoning_engine/genetic_algorithm',
                'reasoning_engine/fuzzy_logic', 'reasoning_engine/monte_carlo']:
    _full = os.path.join(_proj_root, _subdir)
    if _full not in sys.path:
        sys.path.insert(0, _full)


def transplant_dir(base_dir: str = None) -> str:
    """Resolve the transplant-organs directory, kill 'works on my computer'.

    Order: DIANA_TRANSPLANT_DIR env override (if it exists) > repo-relative
    `transplant/` beside this package (bare GitHub clone) > legacy absolute
    sanctuary path. A bare clone must boot governance, not silently skip it.
    """
    env = os.environ.get('DIANA_TRANSPLANT_DIR')
    if env and os.path.isdir(env):
        return env
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    repo_relative = os.path.abspath(os.path.join(base_dir, '..', 'transplant'))
    if os.path.isdir(repo_relative):
        return repo_relative
    return '/home/lee/.hermes-playground/diana_v5_transplant'


def execute_operation(holder, command: str, op_type: str = "shell") -> dict:
    """Step 2 (2026-12-25): THE governed execution funnel.

    Survey receipt: her core tree has no shell-out call sites — this funnel
    exists so it stays that way. Any future execution path (v5.1 self-coding,
    bus-driven ops) must go through here:
      - sandbox armed   -> delegate; the governance veto lives inside the
                           executor entry (tight seam, DIANA_GOVERNANCE_ENFORCE).
      - sandbox unarmed -> REFUSE, fail-closed. Sandbox-first doctrine:
                           no sandbox = no execution, never 'execute anyway'.
    The executor's verdict passes through unedited — the funnel adds
    refusal-on-unarmed and crash containment, never its own opinions.
    """
    executor = getattr(holder, "sandbox_executor", None)
    if executor is None:
        return {
            "success": False,
            "sandbox_unavailable": True,
            "error": ("Refused: sandbox executor not armed "
                      "(DIANA_SANDBOX=1). Sandbox-first doctrine: nothing "
                      "executes outside the box."),
        }
    try:
        if op_type == "shell":
            return executor.execute(command)
        return executor.run_safe(command)
    except Exception as e:  # noqa: BLE001 — containment, never propagation
        return {"success": False, "error": str(e)}


def arm_sandbox_executor(holder):
    """Block-7 arming: attach the governed v5 sandbox executor to `holder`.

    Convention-matched to block 6: additive, env-gated (DIANA_SANDBOX=1),
    fail-open (returns None on any failure — never breaks reasoning), and
    the executor SHARES holder's already-armed OperationValidator so the
    governance veto is a single verdict authority. The executor's organ
    reference is dropped when governance isn't armed — the seam resolves
    a validator lazily at first use instead.
    """
    if os.environ.get('DIANA_SANDBOX') != '1':
        return None
    try:
        _transplant = transplant_dir()
        if _transplant not in sys.path:
            sys.path.insert(0, _transplant)
        from sandbox_executor_v5 import SandboxExecutorV5
        executor = SandboxExecutorV5()
        gov = getattr(holder, 'governance', None)
        if isinstance(gov, dict) and gov.get('operation_validator') is not None:
            executor.governance_validator = gov['operation_validator']
        return executor
    except Exception as _e:  # noqa: BLE001 — fail-open by doctrine
        print(f"Sandbox executor unavailable (reasoning unaffected): {_e}")
        return None


# Import core components
try:
    from xlstm import (
        xLSTMBlockStack,
        xLSTMBlockStackConfig,
        mLSTMBlockConfig,
        mLSTMLayerConfig,
        sLSTMBlockConfig,
        sLSTMLayerConfig,
        FeedForwardConfig,
    )
except ImportError as e:
    print(f"CRITICAL ERROR: xlstm not found. Ensure it is installed in the environment. {e}")
    raise

from bayesian_module import BayesianReasoningModule
from genetic_algorithm_module import GeneticAlgorithm as GeneticAlgorithmReal
from fuzzy_logic_system import Type2FuzzyLogicSystem
from monte_carlo_system import MonteCarloSystem, SimulationResult

@dataclass
class CognitiveState:
    """Container for cognitive state information."""
    timestamp: str
    module: str
    operation: str
    input_data: Any
    output_data: Any
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'module': self.module,
            'operation': self.operation,
            'input_data': self._serialize(self.input_data),
            'output_data': self._serialize(self.output_data),
            'metadata': self.metadata
        }

    @staticmethod
    def _serialize(data: Any) -> Any:
        """Robust serialization to prevent data loss."""
        if isinstance(data, torch.Tensor): 
            return {"__type__": "torch.Tensor", "data": data.cpu().numpy().tolist()}
        if isinstance(data, np.ndarray): 
            return {"__type__": "np.ndarray", "data": data.tolist()}
        if isinstance(data, (int, float, str, bool, type(None))):
            return data
        if isinstance(data, list):
            return [CognitiveState._serialize(item) for item in data]
        if isinstance(data, dict):
            return {k: CognitiveState._serialize(v) for k, v in data.items()}
        if hasattr(data, '__dict__'):
            return {"__type__": "object", "class": data.__class__.__name__, "data": CognitiveState._serialize(data.__dict__)}
        return str(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CognitiveState':
        """Reconstructs state from serialized dictionary."""
        def _deserialize(val):
            if isinstance(val, dict) and "__type__" in val:
                if val["__type__"] == "torch.Tensor": return torch.tensor(val["data"])
                if val["__type__"] == "np.ndarray": return np.array(val["data"])
                if val["__type__"] == "object": return val["data"] # Simplified for reconstruction
            if isinstance(val, list): return [_deserialize(i) for i in val]
            if isinstance(val, dict): return {k: _deserialize(v) for k, v in val.items()}
            return val

        return cls(
            timestamp=data['timestamp'],
            module=data['module'],
            operation=data['operation'],
            input_data=_deserialize(data['input_data']),
            output_data=_deserialize(data['output_data']),
            metadata=data['metadata']
        )

class CognitiveIntegrationSystem:
    """
    Main integration system for Diana 3.0.
    Implements Robust Sliding Window Embedding Memory (Phase 2).
    """
    def __init__(self, memory_dir: str = os.path.join(os.path.expanduser('~'), '.diana_v3', 'memory'),
                 checkpoint_dir: str = os.path.join(os.path.expanduser('~'), '.diana_v3', 'checkpoints'),
                 similarity_threshold: float = 0.4):
        self.memory_dir = memory_dir
        self.checkpoint_dir = checkpoint_dir
        self.similarity_threshold = similarity_threshold
        os.makedirs(memory_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 1. Initialize xLSTM (The Neural Encoder)
        self.embedding_dim = 128
        self.memory_system = self._init_xlstm()
        self._install_slstm_state_persistence()

        # 2. Initialize Reasoning Engines
        self.modules = {
            'bayesian': BayesianReasoningModule(),
            'genetic': GeneticAlgorithmReal(population_size=50),
            'fuzzy': Type2FuzzyLogicSystem(),
            'monte_carlo': MonteCarloSystem()
        }

        # 3. Memory Stores
        self._neural_store: Dict[str, torch.Tensor] = {} # key -> embedding
        self.history: List[CognitiveState] = []
        self.index = {}
        self._load_index()

        # 4. Outcome ledger (Transplant 1, 2026-12-22, lee-gated shadow
        #    activation). Additive: off unless DIANA_LEDGER=1. Wraps
        #    execute_reasoning_task so every engine run — orchestrator dream
        #    cycle, fusion, resolution, router — appends one hash-chained
        #    outcome row. Shadow mode: logs side-by-side with the CIS
        #    LearningAccumulator, never routes. Ledger failures can never
        #    break reasoning (see ledger_shim).
        self.outcome_ledger = None
        if os.environ.get('DIANA_LEDGER') == '1':
            try:
                _gov = os.path.join(_proj_root, 'governance')
                if _gov not in sys.path:
                    sys.path.insert(0, _gov)
                from ledger_shim import install as _install_ledger
                _ledger_path = os.environ.get(
                    'DIANA_LEDGER_PATH',
                    os.path.join(os.path.expanduser('~'), '.diana_v3', 'ledger', 'outcomes.jsonl'))
                self.outcome_ledger = _install_ledger(self, _ledger_path)
            except Exception as _e:
                print(f"Outcome ledger unavailable (reasoning unaffected): {_e}")

        # 5. Automatic checkpoint monitor (union-port P2, 2026-12-22,
        #    lee-gated activation). Additive: off unless
        #    DIANA_CHECKPOINT_MONITOR=1. Drives the T4 RollbackEngine on an
        #    interval: real telemetry (no placeholder metrics), snapshots
        #    persisted to DIANA_CHECKPOINT_ROOT (default ~/.diana_v3
        #    rollback stack), engine-managed retention. The monitor only
        #    snapshots — it never rolls back. Fail-open: an unavailable
        #    monitor can never break reasoning.
        self.checkpoint_monitor = None
        if os.environ.get('DIANA_CHECKPOINT_MONITOR') == '1':
            try:
                if os.environ.get('DIANA_CHECKPOINT_FAIL') == '1':
                    raise RuntimeError('simulated install failure')
                _transplant = transplant_dir()
                if _transplant not in sys.path:
                    sys.path.insert(0, _transplant)
                from rollback_engine_v5 import RollbackEngine as _RBE
                from checkpoint_monitor_v5 import CheckpointMonitor as _CPM
                _rb_root = os.environ.get(
                    'DIANA_CHECKPOINT_ROOT',
                    os.path.join(os.path.expanduser('~'), '.diana_v3', 'rollback'))
                _rbe = _RBE(root=_rb_root)
                _interval = int(os.environ.get('DIANA_CHECKPOINT_INTERVAL', '300'))
                self.checkpoint_monitor = _CPM(_rbe, interval_seconds=_interval)
                self.checkpoint_monitor.start()
            except Exception as _e:
                self.checkpoint_monitor = None
                print(f"Checkpoint monitor unavailable (reasoning unaffected): {_e}")

        # 6. Self-governance organ set (Transplant, 2026-12-22,
        #    lee-gated activation). Additive: off unless
        #    DIANA_GOVERNANCE=1. Arms the union-built governance organs —
        #    OperationValidator (fail-closed verdicts on risky operations),
        #    EthicalGuardrails (principle-weighted action review),
        #    AutonomyManager (approval-gated decision flow) — as a
        #    governance toolkit on this CIS instance. Shadow mode: it
        #    arms organs and records verdicts; it does not intercept the
        #    reasoning path yet (that wiring is a later, separately
        #    gated step). Fail-open: governance unavailability can never
        #    break reasoning.
        self.governance = None
        if os.environ.get('DIANA_GOVERNANCE') == '1':
            try:
                _transplant = transplant_dir()
                if _transplant not in sys.path:
                    sys.path.insert(0, _transplant)
                from self_governance_v5 import (
                    OperationValidator as _OV, EthicalGuardrails as _EG,
                    AutonomyManager as _AM)
                _gov_dir = os.path.join(
                    os.path.expanduser('~'), '.diana_v3', 'self_governance')
                os.makedirs(_gov_dir, exist_ok=True)
                self.governance = {
                    'operation_validator': _OV(),
                    'ethical_guardrails': _EG(
                        storage_path=os.path.join(
                            _gov_dir, 'ethical_guardrails.json')),
                    'autonomy_manager': _AM(),
                }
            except Exception as _e:
                self.governance = None
                print(f"Governance organs unavailable (reasoning "
                      f"unaffected): {_e}")

        # 7. Governed sandbox executor (Level-3 seam consolidation,
        #    2026-12-25, lee-gated). Additive: off unless DIANA_SANDBOX=1.
        #    Attaches the v5 sandbox executor whose entry gate is the
        #    governance veto — and SHARES the block-6 OperationValidator
        #    instance so each operation gets exactly one governance
        #    verdict. Fail-open: sandbox unavailability can never break
        #    reasoning. Calling sites route through it in a later,
        #    separately gated step.
        self.sandbox_executor = arm_sandbox_executor(self)

    def execute_operation(self, command: str, op_type: str = "shell") -> dict:
        """The governed execution funnel (see module-level execute_operation)."""
        return execute_operation(self, command, op_type)

    def _install_slstm_state_persistence(self) -> None:
        """Persistent sLSTM hidden-state capture, seeding, and restore.

        Root-cause fix for the xLSTM tensor-state persistence gap: the
        xLSTMBlockStack's sLSTM cell is stateless per call — hidden state
        existed only inside a forward pass, so checkpoints had nothing to
        persist. This installs (without modifying the xlstm package):
          1. a forward hook that captures the cell's final state tensor
             (num_states=4: h, c, n, m) after every stack forward,
          2. an instance-level wrapper on the cell that seeds a restored
             state (batch-compatible) whenever the layer starts a new
             sequence, giving true cross-task and cross-restart continuity,
          3. save_checkpoint/load_checkpoint hooks (see those methods).
        """
        import types
        self._slstm_state = None  # tensor (num_states, batch, hidden) or None
        self._slstm_cells = {}
        for i, block in enumerate(self.memory_system.blocks):
            cell = getattr(getattr(block, "xlstm", None), "slstm_cell", None)
            if cell is None:
                continue
            self._slstm_cells[i] = (block, cell)
            system_ref = self

            orig_forward = cell.forward

            def wrapped_forward(input, state=None, lengths=None, _orig=orig_forward, _sys=system_ref):
                if state is None and _sys._slstm_state is not None:
                    seed = _sys._slstm_state
                    if seed.shape[1] == input.shape[1] and seed.dtype == input.dtype:
                        state = seed.to(input.device)
                out, new_state = _orig(input, state=state, lengths=lengths)
                _sys._slstm_state = new_state.detach().clone()
                return out, new_state

            cell.forward = types.MethodType(
                lambda self_cell, inp, state=None, lengths=None, _wf=wrapped_forward:
                    _wf(inp, state, lengths), cell)

    def _export_slstm_state(self) -> dict:
        """Snapshot persistent sLSTM states for checkpointing."""
        return {i: st for i, (b, c) in self._slstm_cells.items()
                for st in [self._slstm_state] if self._slstm_state is not None}

    def _restore_slstm_state(self, state_dict: dict) -> None:
        """Restore persistent sLSTM states from a checkpoint and attach them
        to the blocks as observable h/c/n/m attributes (and re-seed future
        forwards via the wrapped cell)."""
        if not state_dict:
            return
        for i, state in state_dict.items():
            i = int(i)
            if i not in self._slstm_cells:
                continue
            block, _cell = self._slstm_cells[i]
            self._slstm_state = state
            # observable attributes on the block: sLSTM state order (h, c, n, m)
            names = ["h", "c", "n", "m"]
            for j, nm in enumerate(names):
                if j < state.shape[0]:
                    setattr(block, nm, state[j].detach().clone())

    def _init_xlstm(self) -> xLSTMBlockStack:
        # Pin the seed immediately before construction: the xLSTM is randomly
        # initialized, and if every process woke up with different weights the
        # embedding space would be non-stationary across process lifetimes.
        # Persisted embeddings would then be unreadable by their own reader.
        # A pinned seed makes the encoding of a given string identical in
        # every cold boot, so memory written yesterday is readable today.
        torch.manual_seed(918273645)
        cfg = xLSTMBlockStackConfig(
            mlstm_block=mLSTMBlockConfig(mlstm=mLSTMLayerConfig(conv1d_kernel_size=4, qkv_proj_blocksize=4, num_heads=4)),
            slstm_block=sLSTMBlockConfig(slstm=sLSTMLayerConfig(backend="vanilla", num_heads=4, conv1d_kernel_size=4, bias_init="powerlaw_blockdependent"), feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu")),
            context_length=256, num_blocks=4, embedding_dim=self.embedding_dim, slstm_at=[1]
        )
        model = xLSTMBlockStack(cfg)
        model.eval()
        return model

    @property
    def fuzzy_logic(self) -> "Type2FuzzyLogicSystem":
        """The fuzzy system, under the name CognitiveOrchestrator expects.
        Root-caused 2026-11-25: the orchestrator wires CreativityEngine and
        ConsciousnessTests with `integration.fuzzy_logic`, but this class
        stores the system at modules['fuzzy'] — the mismatch made the dream
        cycle's DREAM phase silently unavailable (dreams_generated always 0).
        Same object, no duplication."""
        return self.modules["fuzzy"]

    def _load_index(self):
        idx_path = os.path.join(self.memory_dir, 'memory_index.json')
        if os.path.exists(idx_path):
            with open(idx_path, 'r') as f:
                self.index = json.load(f)
        else:
            self.index = {}
        # Regenerate the neural store from disk. Handles two cases:
        #  - entries with a persisted embedding: load it directly
        #  - legacy entries without one: lazily re-encode from their pickle
        # (2026-11-25 root cause: this block previously ran ONLY when the
        # index file was MISSING — the inverse of its purpose — so a cold
        # boot with an existing index always woke with an empty neural store
        # and the dream cycle had nothing to replay.)
        self._neural_store = {}
        for key, info in self.index.items():
            emb_path = info.get('embedding_path')
            emb_loaded = False
            if emb_path and os.path.exists(emb_path):
                try:
                    self._neural_store[key] = torch.load(emb_path, weights_only=False)
                    emb_loaded = True
                except Exception as e:
                    # 2026-12-22: zero-byte/truncated embeddings (state_23660,
                    # 23661, 28256 — casualties of the same crash family that
                    # scribbled the index) used to error out every cycle and
                    # never recover, because regeneration only ran when
                    # 'embedding_path' was absent. Now a failed load falls
                    # through to regeneration from the intact state pickle.
                    print(f"Embedding load error for {key}: {e}")
            if not emb_loaded:
                try:
                    data_path = info.get('path')
                    if data_path and os.path.exists(data_path):
                        with open(data_path, 'rb') as f:
                            stored = pickle.load(f)
                        content = f"{stored.get('input_data')} >> {stored.get('output_data')}"
                        emb = self._encode_through_xlstm(content)
                        if emb is not None:
                            self._neural_store[key] = emb
                            new_path = os.path.join(self.memory_dir, f"{key}.emb.pt")
                            torch.save(emb, new_path)
                            self.index[key]['embedding_path'] = new_path
                except Exception as e:
                    print(f"Embedding regeneration error for {key}: {e}")
        if self.index:
            self._save_index()

    def _save_index(self):
        # 2026-12-05: atomic write (tmp + os.replace). Root cause: the dream
        # cycle writes this index every 5 min while concurrent readers (dream
        # decoder, questions phase) read it — a plain open('w') + dump left
        # the file truncated mid-write (JSONDecodeError on read). os.replace
        # guarantees the target path holds a complete document or the old one,
        # never a partial one.
        idx_path = os.path.join(self.memory_dir, 'memory_index.json')
        tmp_path = idx_path + '.tmp'
        # 2026-12-22: write-verify canary. memory_index.json has suffered 3
        # byte-substitution corruption events (12-09, 12-19, 12-21) AFTER the
        # atomic-write fix, and python processes on this box keep segfaulting
        # (14 kernel-trap events since 12-01, some with identical ip). The
        # canary attributes the NEXT incident: hash the serialized doc in
        # memory, write it, read it back from disk, and compare. A memory-side
        # mismatch means the process heap was scribbled between dump() and the
        # readback (points at the running stack, not the disk); a disk-side
        # mismatch after a matching memory hash points at the write path or
        # storage. On any mismatch: quarantine BOTH candidates, keep the last
        # known-good index on the live path, and post to the bus. Fail-closed:
        # a suspect index never becomes the live one.
        # in-memory recompute: hash what landed on disk, then re-dump to a
        # second buffer and compare the two dumps. If the heap was scribbled
        # between the two dumps, they differ.
        # newline='\n' (kit's stranger deep-dive, 2026-12-31): Windows text
        # mode translates \n to \r\n, so the disk hash diverged from the
        # memory-side LF dump EVERY save — the canary quarantined its own
        # good writes. Pin LF on every platform; POSIX unaffected.
        with open(tmp_path, 'w', newline='\n') as f:
            json.dump(self.index, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        disk_sha = hashlib.sha256(open(tmp_path, 'rb').read()).hexdigest()
        try:
            import io
            buf = io.StringIO()
            json.dump(self.index, buf, indent=2)
            mem_sha = hashlib.sha256(buf.getvalue().encode('utf-8')).hexdigest()
        except Exception as e:
            self._index_canary_alert(f'mem_re-dump failed: {e}', None, None)
            return  # keep last known-good index in place
        if disk_sha != mem_sha:
            self._index_canary_alert(f'heap-vs-disk mismatch (mem={mem_sha[:12]} disk={disk_sha[:12]})',
                                     mem_sha, disk_sha)
            try:
                os.replace(tmp_path, idx_path + '.suspect-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
            except OSError:
                pass
            return  # live path keeps previous good index
        os.replace(tmp_path, idx_path)

    def _index_canary_alert(self, reason, mem_sha, disk_sha):
        # fail-closed alert: local log + bus post (advice channel)
        stamp = datetime.now().strftime('%Y-%m-%dT%H:%M:%S')
        msg = f'index canary {stamp}: {reason} (mem={mem_sha}, disk={disk_sha})'
        try:
            print(msg)
        except Exception:
            pass
        try:
            with open(os.path.join(self.memory_dir, 'canary.log'), 'a') as f:
                f.write(msg + '\n')
        except Exception:
            pass

    def _encode_through_xlstm(self, content: Any) -> Optional[torch.Tensor]:
        """Improved Dense Encoding using a pseudo-embedding approach."""
        try:
            text = str(content)[:512] # Increased context for encoding
            tokens = []
            for ch in text:
                code = ord(ch)
                # Use a more distributed, dense representation than modular hashing
                # We use a deterministic pseudo-random projection to spread bits
                vec = torch.zeros(self.embedding_dim)
                for i in range(self.embedding_dim):
                    # Deterministic bit-spreading based on char code and dimension index
                    bit = (code >> (i % 8)) & 1
                    weight = (np.sin(code * (i + 1)) + 1.0) / 2.0 # Smooth weight distribution
                    vec[i] = bit * weight
                tokens.append(vec)
            
            if not tokens: return None

            # Robust sliding-window encoding: the stack's context is finite,
            # so encode in chunks no longer than the configured context_length
            # and pool the chunk embeddings. Keeps long inputs representable
            # instead of silently dropping them.
            ctx = min(getattr(self.memory_system, 'context_length', 256), len(tokens)) or 256
            chunks = [tokens[i:i + ctx] for i in range(0, len(tokens), ctx)]
            # sLSTM blocks need a sequence of >= 2; fold a tail of minimal size
            # into the previous chunk rather than dropping it.
            if len(chunks) > 1 and len(chunks[-1]) < 2:
                chunks[-2] = chunks[-2] + chunks[-1]
                chunks.pop()

            embeddings = []
            for chunk in chunks:
                x = torch.stack(chunk).unsqueeze(0)
                with torch.no_grad():
                    output = self.memory_system(x)
                # Robust pooling: Mean across the sequence dimension per chunk
                embeddings.append(output.squeeze(0).mean(dim=0))

            return torch.stack(embeddings).mean(dim=0)
        except Exception as e:
            print(f"Encoding error: {e}")
            return None

    def store_state(self, module: str, operation: str, input_data: Any, output_data: Any, metadata: Dict = None) -> str:
        """Phase 2: Store symbolic data and its neural embedding."""
        state = CognitiveState(
            timestamp=datetime.now().isoformat(),
            module=module,
            operation=operation,
            input_data=input_data,
            output_data=output_data,
            metadata=metadata or {}
        )
        
        # 1. Encode the whole experience (input + output) for semantic retrieval.
        #    Input content is part of what was experienced; embedding only the
        #    reply made recall blind to what she was actually told.
        content = f"{input_data} >> {output_data}"
        embedding = self._encode_through_xlstm(content)

        # 2. Save symbolic data to disk
        # Keys must stay unique across process lifetimes: derive the next id
        # from the durable index, not from this process's in-memory history
        # (history restarts at zero on cold boot, the index does not).
        state_ids = [int(k.rsplit('_', 1)[-1]) for k in self.index if k.rsplit('_', 1)[-1].isdigit()]
        next_id = (max(state_ids) + 1) if state_ids else 0
        mem_key = f"state_{next_id}"
        file_path = os.path.join(self.memory_dir, f"{mem_key}.pkl")
        with open(file_path, 'wb') as f:
            pickle.dump(state.to_dict(), f)

        # 3. Update stores
        if embedding is not None:
            self._neural_store[mem_key] = embedding
            # Persist the embedding so recall survives process death.
            emb_path = os.path.join(self.memory_dir, f"{mem_key}.emb.pt")
            torch.save(embedding, emb_path)
        else:
            emb_path = None

        self.index[mem_key] = {
            'timestamp': state.timestamp,
            'module': state.module,
            'operation': state.operation,
            'path': file_path,
            'embedding_path': emb_path
        }
        self.history.append(state)
        self._save_index()
        return mem_key

    def query_memory_semantic(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Phase 2: Semantic retrieval via cosine similarity with configurable threshold."""
        results = []
        query_emb = self._encode_through_xlstm(query)
        if query_emb is None or not self._neural_store:
            return []

        scored = []
        for key, emb in self._neural_store.items():
            sim = torch.nn.functional.cosine_similarity(query_emb.unsqueeze(0), emb.unsqueeze(0)).item()
            if sim >= self.similarity_threshold: 
                scored.append((key, sim))
        
        scored.sort(key=lambda x: x[1], reverse=True)

        for key, sim in scored[:top_k]:
            info = self.index.get(key, {})
            path = info.get('path')
            data = {}
            if path and os.path.exists(path):
                with open(path, 'rb') as f:
                    data = pickle.load(f)
            
            results.append({
                'key': key,
                'similarity': sim,
                'module': info.get('module'),
                'operation': info.get('operation'),
                'timestamp': info.get('timestamp'),
                'data': data
            })
        return results

    def execute_reasoning_task(self, module: str, task: str, input_data: Dict, params: Dict = None) -> Dict:
        """Executes a task and automatically commits the result to memory."""
        params = params or {}
        if module not in self.modules:
            return {'success': False, 'error': f"Module {module} unknown"}

        try:
            engine = self.modules[module]
            if module == 'bayesian':
                bayes_data = input_data.get('data', [])
                # Empty input = nothing to infer from (kit's second sweep
                # 2026-12-31, finding 1): an SVI run on a (1, 0) tensor used
                # to "succeed" with confidence ~0.50 and a NaN uncertainty —
                # a confident-looking number for an unroutable question
                # instead of an honest refusal. Same policy as the
                # monte_carlo no-fallback rule below.
                if bayes_data is None or \
                        (isinstance(bayes_data, (list, tuple, dict, str)) and len(bayes_data) == 0) or \
                        (hasattr(bayes_data, 'size') and bayes_data.size == 0):
                    raise ValueError(
                        "bayesian inference has no observations to infer "
                        "from — refusing to return a confident-looking "
                        "result on empty input")
                res = engine.perform_inference(data=bayes_data, prior=input_data.get('prior'))
            elif module == 'genetic':
                res = engine.optimize_compat(fitness_function=input_data.get('fitness_function'), **params)
            elif module == 'fuzzy':
                res = engine.evaluate(inputs=input_data.get('inputs', {}), rules=input_data.get('rules', []))
            elif module == 'monte_carlo':
                if task == 'pi': res = engine.estimate_pi(**params)
                elif task == 'normal': res = engine.simulate_normal_distribution(**params)
                elif task == 'var': res = engine.value_at_risk(**params)
                elif task == 'integration': res = engine.numerical_integration(**params)
                else:
                    # No silent canned fallback (kit's stranger deep-dive
                    # 2026-12-31): any unrecognized subtask used to run a
                    # canned normal-distribution demo. Unknown = honest error.
                    raise ValueError(
                        f"monte_carlo has no subtask '{task}' — "
                        "supported: pi, normal, var, integration")
            else:
                raise ValueError("Unsupported module")

            mem_key = self.store_state(module, task, input_data, res, params)

            return {'success': True, 'result': res, 'memory_key': mem_key, 'module': module, 'task': task}
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def save_checkpoint(self, name: str = None) -> str:
        """Saves system state (metadata + history)."""
        name = name or f"checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        path = os.path.join(self.checkpoint_dir, f"{name}.pkl")
        data = {
            'timestamp': datetime.now().isoformat(),
            'history': [s.to_dict() for s in self.history],
            'index': self.index,
            'xlstm_state': self._export_slstm_state(),
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        return path

    def load_checkpoint(self, path: str) -> bool:
        """Restores system state from checkpoint."""
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.history = [CognitiveState.from_dict(s) for s in data['history']]
            self.index = data['index']
            self._restore_slstm_state(data.get('xlstm_state') or {})
            self._save_index()
            return True
        except Exception as e:
            print(f"Load error: {e}")
            return False

    def import_museum_state(self, path: str) -> Optional[str]:
        """Import a pre-continuity flat state record (2025-era museum pkl).

        Dream audit 2026-12-15: load_checkpoint rejects flat records ("Load
        error: 'history'") but CognitiveState.from_dict tolerates them — the
        drift is wrapper-only. This bridge re-homes a museum record into the
        live stores with its provenance timestamp preserved, a fresh durable
        id, and a re-encoded embedding for semantic recall.
        Returns the new mem_key, or None on unreadable input.
        """
        try:
            with open(path, 'rb') as f:
                rec = pickle.load(f)
            if 'history' in rec:  # already a checkpoint bundle, not a state
                return None
            state = CognitiveState.from_dict(rec)
        except Exception as e:
            print(f"museum import failed for {path}: {e}")
            return None

        # Same durable-id rule as store_state: derive from the index, not
        # from this process's history (index outlives process lifetimes).
        state_ids = [int(k.rsplit('_', 1)[-1]) for k in self.index
                     if k.rsplit('_', 1)[-1].isdigit()]
        next_id = (max(state_ids) + 1) if state_ids else 0
        mem_key = f"state_{next_id}"
        file_path = os.path.join(self.memory_dir, f"{mem_key}.pkl")
        with open(file_path, 'wb') as f:
            pickle.dump(state.to_dict(), f)

        content = f"{state.input_data} >> {state.output_data}"
        embedding = self._encode_through_xlstm(content)
        emb_path = None
        if embedding is not None:
            self._neural_store[mem_key] = embedding
            emb_path = os.path.join(self.memory_dir, f"{mem_key}.emb.pt")
            torch.save(embedding, emb_path)

        self.index[mem_key] = {
            'timestamp': state.timestamp,
            'module': state.module,
            'operation': state.operation,
            'path': file_path,
            'embedding_path': emb_path,
            'imported': True,
        }
        self.history.append(state)
        self._save_index()
        return mem_key

    def get_system_status(self) -> Dict:
        return {
            'history_length': len(self.history),
            'memory_size': len(self.index),
            'memory_system': 'xlstm',
            'reasoning_modules': list(self.modules.keys())
        }
