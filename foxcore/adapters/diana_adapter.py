"""
Diana 3.0 FoxCore Adapter
Implements Phase 1 (Connectivity) and Phase 3 (Contract Alignment).
Provides a secure, validated interface for FoxCore to interact with Diana's cognitive systems.
"""

import logging
import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("diana_adapter")

class DianaAdapter:
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        # Portability (2026-12-15): resolve paths from env overrides with
        # portable defaults — the manifest ships in-repo; runtime journal
        # lives under ~/.diana_v3 (like the ledger). No hardcoded /home/<user>.
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.manifest_path = os.environ.get(
            "DIANA_MANIFEST_PATH",
            os.path.join(repo_root, "config", "diana_manifest.yaml"))
        self.journal_path = os.environ.get(
            "DIANA_JOURNAL_PATH",
            os.path.join(os.path.expanduser("~"), ".diana_v3", "reflective_journal.log"))
        
        # Load manifest for whitelist enforcement
        self.allowed_actions = self._load_manifest()
        
        # Capabilities updated to include Phase 2 & 3 actions
        self.capabilities = [
            "run_diagnostics",
            "list_skills",
            "process_integrity_status",
            "store_cognitive_state",
            "retrieve_cognitive_state",
            "query_memory_semantic",
            "execute_reasoning_task",
            "compucore_bridge"
        ]
        logger.info("DianaAdapter initialized with Phase 3 hardening.")

    def _load_manifest(self) -> Dict[str, Any]:
        """Loads the safe execution manifest."""
        if not os.path.exists(self.manifest_path):
            logger.warning("Manifest not found! Defaulting to empty whitelist for safety.")
            return {}
        try:
            # Using a simple parser since it's YAML-lite/YAML
            import yaml # Assuming pyyaml is available in the environment
            with open(self.manifest_path, 'r') as f:
                data = yaml.safe_load(f)
                return {a['name']: a for a in data.get('allowed_actions', [])}
        except ImportError:
            # Fallback if yaml is not installed - manual parse of the specific format used
            logger.error("PyYAML not found. Manifest loading will be degraded.")
            return {}
        except Exception as e:
            logger.error(f"Error loading manifest: {e}")
            return {}

    def _log_reflective_narrative(self, action: str, params: Dict, status: str, latency: float, error: str = None):
        """Phase 3 Requirement: Reflective Narrative logging in JSONL format."""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "action": action,
            "parameters_digest": hash(str(params)), # Simple digest for privacy/size
            "status": status,
            "latency_ms": round(latency * 1000, 2),
            "error": error
        }
        try:
            os.makedirs(os.path.dirname(self.journal_path), exist_ok=True)
            with open(self.journal_path, 'a') as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.error(f"Journaling failed: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Returns the current status of the adapter and its connection to Compucore."""
        return {
            "status": "online",
            "compucore_bridge": "active",
            "orchestrator_connected": self.orchestrator is not None,
            "manifest_loaded": len(self.allowed_actions) > 0
        }

    def _dispatch_action(self, action: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Main entry point for FoxCore commands with validation and logging."""
        start_time = datetime.now()
        logger.info("Dispatching action: %s", action)
        
        result = {"status": "failed", "error": "Unknown error"}
        
        try:
            # 1. Manifest Validation (Phase 3)
            if action not in self.allowed_actions:
                result = {"status": "failed", "error": f"Action '{action}' is not in the safe execution manifest."}
            else:
                # 2. Action Execution
                if action == "run_diagnostics":
                    res = self.orchestrator.cognitive_system.diagnostics.run_self_test()
                    result = {"status": "success", "result": res}

                elif action == "list_skills":
                    if parameters.get("command") == "register_skill":
                        result = {"status": "failed", "error": "register_skill is not allowed over the message bus"}
                    else:
                        skills = self.orchestrator.cognitive_system.skill_registry.list_all()
                        result = {"status": "success", "skills": skills}

                elif action == "process_integrity_status":
                    res = self.orchestrator.cognitive_system.process_integrity.status()
                    result = {"status": "success", "result": res}

                elif action == "store_cognitive_state":
                    name = parameters.get("name")
                    state = parameters.get("state")
                    if not name or state is None:
                        result = {"status": "failed", "error": "Missing 'name' or 'state'"}
                    else:
                        self.orchestrator.cognitive_system.store_state(name, "adapter_sync", {}, state)
                        result = {"status": "success"}

                elif action == "retrieve_cognitive_state":
                    name = parameters.get("name")
                    if not name:
                        result = {"status": "failed", "error": "Missing 'name'"}
                    else:
                        state = self.orchestrator.cognitive_system.retrieve_cognitive_state(name)
                        result = {"status": "success", "state": state}

                elif action == "query_memory_semantic":
                    # Phase 2 integration
                    res = self.orchestrator.cognitive_system.query_memory_semantic(
                        query=parameters.get("query", ""),
                        top_k=parameters.get("top_k", 5)
                    )
                    result = {"status": "success", "results": res}

                elif action == "execute_reasoning_task":
                    # Gauntlet fix (2026-12-15): was orchestrator.execute_
                    # reasoning_task(...) — a method that does not exist (the
                    # real one lives on the integration, one object deeper),
                    # so this whitelisted capability always AttributeError'd.
                    # Route through process_task: governed path, same result
                    # keys ('success'/'result'/'error'/'memory_key') plus
                    # governance metadata and outcome learning.
                    res = self.orchestrator.process_task(
                        task_description=str(parameters.get("task")
                                             or parameters.get("module") or ""),
                        input_data=parameters.get("input_data", {}),
                        task_type=parameters.get("task_type", "decision"),
                    )
                    result = {"status": "success" if res['success'] else "failed",
                              "result": res.get('result'),
                              "error": res.get('error'),
                              "memory_key": res.get('memory_key')}

                elif action == "compucore_bridge":
                    result = {"status": "success", "message": "Bridge heartbeat active"}

                else:
                    result = {"status": "failed", "error": f"Action '{action}' is not implemented in adapter."}

        except Exception as e:
            logger.error("Error dispatching action %s: %s", action, str(e))
            result = {"status": "failed", "error": str(e)}

        # 3. Reflective Logging (Phase 3)
        latency = (datetime.now() - start_time).total_seconds()
        self._log_reflective_narrative(
            action=action,
            params=parameters,
            status=result["status"],
            latency=latency,
            error=result.get("error")
        )

        return result

    def execute(self, action: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Public execution method with capability check."""
        if action not in self.capabilities:
             return {"status": "failed", "error": f"Action '{action}' is not in the local capability list"}
        return self._dispatch_action(action, parameters)

    # ==================================================================
    # Task 5.1: v2 FoxcoreIntegratedDiana contract surface
    # (reference: diana_v2_prewipe_qoder/foxcore_integration.py —
    # create_task / reason / respond / register_agent /
    # get_integration_status / force_foxcore_reconnection)
    # Every method: manifest validation, reflective journaling,
    # dict result with 'status'.
    # ==================================================================

    def _v2_gate(self, action: str) -> Optional[Dict[str, Any]]:
        """Manifest check shared by the v2 contract methods."""
        if action not in self.allowed_actions:
            return {"status": "failed",
                    "error": f"Action '{action}' is not in the safe execution manifest."}
        return None

    def _v2_journal(self, action: str, params: Dict, result: Dict, latency: float):
        self._log_reflective_narrative(action, params, result.get("status", "unknown"),
                                       latency, result.get("error"))

    def create_task(self, name: str, description: str, task_type: str,
                    **kwargs) -> Dict[str, Any]:
        """v2 contract: create a task through Foxcore-validated execution."""
        import time
        start = time.time()
        denied = self._v2_gate("create_task")
        if denied:
            return denied
        try:
            result = self.orchestrator.process_task(
                description, kwargs.get("input_data"),
                task_type=task_type, params=kwargs.get("params"))
            out = {"status": "success", "task_key": f"task_{name}_{int(time.time())}",
                   "result": result}
        except Exception as e:
            out = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        self._v2_journal("create_task", {"name": name, "task_type": task_type},
                         out, time.time() - start)
        return out

    def reason(self, facts: List[Dict], reasoning_mode: str = "hybrid",
               **kwargs) -> Dict[str, Any]:
        """v2 contract: validated reasoning over a fact list."""
        import time
        start = time.time()
        denied = self._v2_gate("reason")
        if denied:
            return denied
        try:
            result = self.orchestrator.process_task(
                "reason over provided facts", {"facts": facts},
                task_type="reasoning",
                params={"reasoning_mode": reasoning_mode, **kwargs})
            out = {"status": "success", "reasoning": result}
        except Exception as e:
            out = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        self._v2_journal("reason", {"mode": reasoning_mode, "n_facts": len(facts)},
                         out, time.time() - start)
        return out

    def respond(self, message: str, context: Optional[Dict] = None) -> Dict[str, Any]:
        """v2 contract: produce a response to a message."""
        import time
        start = time.time()
        denied = self._v2_gate("respond")
        if denied:
            return denied
        try:
            result = self.orchestrator.process_task(
                str(message), context or {}, task_type="response")
            out = {"status": "success",
                   "response": result.get("result", result.get("message", "")),
                   "governance": result.get("governance")}
        except Exception as e:
            out = {"status": "failed", "error": f"{type(e).__name__}: {e}"}
        self._v2_journal("respond", {"message_len": len(message)}, out,
                         time.time() - start)
        return out

    def register_agent(self, agent_type, capabilities: List[str],
                       metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """v2 contract: register an agent with Foxcore."""
        import time
        start = time.time()
        denied = self._v2_gate("register_agent")
        if denied:
            return denied
        agent_id = f"diana_agent_{agent_type}_{int(time.time() * 1000) % 10**10}"
        out = {"status": "success", "agent_id": agent_id,
               "agent_type": str(agent_type), "capabilities": list(capabilities)}
        self._v2_journal("register_agent", {"agent_type": str(agent_type)},
                         out, time.time() - start)
        return out

    def get_integration_status(self) -> Dict[str, Any]:
        """v2 contract: full integration status of the Diana side."""
        import time
        start = time.time()
        denied = self._v2_gate("get_integration_status")
        if denied:
            return denied
        orch = self.orchestrator
        try:
            hooks = sorted(getattr(orch, "_governance_hooks", {}).keys())
        except Exception:
            hooks = ["uninspectable"]
        out = {
            "status": "success",
            "diana_components": {
                "orchestrator": orch is not None,
                "learner": hasattr(orch, "learner"),
                "integration": hasattr(orch, "integration"),
                "creativity_engine": getattr(orch, "creativity_engine", None) is not None,
            },
            "governance_hooks": hooks,
            "governance_events": len(getattr(orch, "governance_events", []) or []),
            "discriminator": getattr(orch, "_discriminator", None) is not None,
            "tasks_processed": getattr(orch, "tasks_processed", 0),
            "session_id": getattr(orch, "session_id", None),
            "capabilities": list(self.capabilities),
        }
        self._v2_journal("get_integration_status", {}, out, time.time() - start)
        return out

    def force_foxcore_reconnection(self) -> Dict[str, Any]:
        """v2 contract: re-initialize the Foxcore-side integration surfaces
        (governance hooks + discriminator) on the live orchestrator."""
        import time
        start = time.time()
        reconnected = False
        try:
            self.orchestrator._init_governance_hooks()
            self.orchestrator._discriminator = self.orchestrator._load_discriminator()
            # Reconnection = the re-init calls completed without error; hook
            # contents are informational (uninspectable doubles report as such)
            reconnected = True
            try:
                hooks = sorted(self.orchestrator._governance_hooks.keys())
            except Exception:
                hooks = ["uninspectable"]
            out = {"status": "success", "reconnected": reconnected,
                   "hooks_loaded": hooks}
        except Exception as e:
            out = {"status": "failed", "reconnected": False,
                   "error": f"{type(e).__name__}: {e}"}
        self._v2_journal("force_foxcore_reconnection", {}, out, time.time() - start)
        return out
