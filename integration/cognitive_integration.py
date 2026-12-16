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
            if emb_path and os.path.exists(emb_path):
                try:
                    self._neural_store[key] = torch.load(emb_path, weights_only=False)
                except Exception as e:
                    print(f"Embedding load error for {key}: {e}")
            elif 'embedding_path' not in info:
                # Legacy memory: rebuild the embedding from stored experience.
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
        with open(tmp_path, 'w') as f:
            json.dump(self.index, f, indent=2)
        os.replace(tmp_path, idx_path)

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
                res = engine.perform_inference(data=input_data.get('data', []), prior=input_data.get('prior'))
            elif module == 'genetic':
                res = engine.optimize_compat(fitness_function=input_data.get('fitness_function'), **params)
            elif module == 'fuzzy':
                res = engine.evaluate(inputs=input_data.get('inputs', {}), rules=input_data.get('rules', []))
            elif module == 'monte_carlo':
                if task == 'pi': res = engine.estimate_pi(**params)
                else: res = engine.simulate_normal_distribution(**params)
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
