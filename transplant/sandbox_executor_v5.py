"""sandbox_executor_v5 — Transplant 5 (rollback's twin): run risky ops in a box.

Ported from Diana_v2/security/sandbox_executor.py, canonical sha256
bb71032a7d48 (2025-08-17 build). Defects fixed vs donor:
  1. execute() dead-on-arrival (its subprocess wrapper was rejected by its
     own validate_code) -> shell execution now goes through the container
     backend WITHOUT self-rejection, and is refused locally (fail-closed).
  2. Hard docker dependency in import/constructor -> lazy, optional;
     constructor never side-effects.
  3. Unused temp-file write removed.
  4. SQLite audit default path moved to ~/.diana_v3/ledger/, mkdir'd.

Security stance (unchanged from donor where sound):
  - Local backend evaluates ONLY single expressions whose AST nodes are all
    in {Expression, Constant, BinOp, UnaryOp}, with no builtins, in a
    separate process killed hard at timeout.
  - Everything else requires the container backend; without Docker the
    answer is a clear refusal, never local execution of unvalidated code.
"""

import ast
import json
import logging
import multiprocessing
import os
import sqlite3
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

# Optional container backend — never a constructor requirement.
try:
    import docker as _docker
except ImportError:
    _docker = None


class SandboxSecurityError(Exception):
    """Raised for security violations inside the sandbox worker."""


# v5 fix (donor defect #6): ast.walk yields operator nodes (Add, Mult,
# Pow, USub, ...) which the donor's allowlist omitted — so the donor's
# "restricted eval" path rejected EVERY expression with an operator.
# Arithmetic operator nodes are pure data; allowing them is required for
# the eval path to mean anything. Nothing callable/named is allowed.
_SAFE_NODES = tuple(
    [ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp]
    + [getattr(ast, n) for n in
       ("Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
        "USub", "UAdd")
       if hasattr(ast, n)]
)


def sandbox_worker(code, return_queue):
    """Donor's restricted worker: AST-node allowlist + no builtins eval."""
    try:
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Error: No code provided.")
        tree = ast.parse(code, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _SAFE_NODES):
                raise SandboxSecurityError(
                    "Security Violation: Unsafe code detected.")
        result = eval(compile(tree, filename="<ast>", mode="eval"),
                      {"__builtins__": {}})
        return_queue.put(("success", result))
    except Exception as e:  # noqa: BLE001 — worker boundary
        return_queue.put(("error", str(e)))


class SandboxExecutorV5:
    """Fail-closed sandbox: restricted local eval + optional container."""

    DEFAULT_CONFIG = {
        "security": {
            "sandbox": {
                "timeout": 10,
                "max_memory": "512m",
                "enabled": True,
                "cpu_quota": 100000,
                "network_disabled": True,
                "readonly_filesystem": True,
            }
        }
    }

    def __init__(self, config=None, timeout=10, max_memory="512m",
                 network_disabled=True):
        self.config = config or self.DEFAULT_CONFIG
        sandbox_config = self.config.get("security", {}).get("sandbox", {})
        self.timeout = (timeout if timeout != 10
                        else sandbox_config.get("timeout", 10))
        self.max_memory = (max_memory if max_memory != "512m"
                           else sandbox_config.get("max_memory", "512m"))
        self.network_disabled = (
            network_disabled if network_disabled is not True
            else sandbox_config.get("network_disabled", True))
        self.readonly_filesystem = sandbox_config.get(
            "readonly_filesystem", True)
        self.container_prefix = "diana_v5_sandbox_"
        # Lazy probe: no import-time or construction-time side effects.
        self._client = None
        self._client_probed = False

    # --- container backend --------------------------------------------------

    @property
    def container_available(self) -> bool:
        if not self._client_probed:
            self._client_probed = True
            if _docker is not None:
                try:
                    self._client = _docker.from_env()
                    self._client.ping()
                except Exception as e:  # daemon down / perms
                    logger.info("Docker daemon unavailable: %s", e)
                    self._client = None
        return self._client is not None

    # --- static validation (container path gate) ----------------------------

    TRULY_DANGEROUS_MODULES = [
        "subprocess", "pty", "popen", "commands",
        "exec", "eval", "compile", "execfile", "__builtins__",
        "signal", "ctypes",
    ]
    DANGEROUS_FUNCTIONS = [
        "exec", "eval", "compile", "execfile", "open", "file", "input",
        "system", "popen", "spawn", "fork", "call", "Popen",
        "getattr", "setattr", "delattr", "globals", "locals", "__import__",
    ]

    def validate_code(self, code: str) -> bool:
        """Donor's AST security gate, kept (verified sound on read)."""
        try:
            tree = ast.parse(code)
            violations = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for name in node.names:
                        parts = name.name.split(".")
                        if any(p in self.TRULY_DANGEROUS_MODULES
                               for p in parts):
                            violations.append(
                                f"restricted import: {name.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module and any(
                            p in self.TRULY_DANGEROUS_MODULES
                            for p in node.module.split(".")):
                        violations.append(
                            f"restricted import-from: {node.module}")
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and \
                            node.func.id in self.DANGEROUS_FUNCTIONS:
                        violations.append(
                            f"restricted call: {node.func.id}")
                    elif isinstance(node.func, ast.Attribute):
                        if node.func.attr in self.DANGEROUS_FUNCTIONS:
                            violations.append(
                                f"restricted method: {node.func.attr}")
                        if isinstance(node.func.value, ast.Name) and \
                                node.func.value.id in \
                                self.TRULY_DANGEROUS_MODULES:
                            violations.append(
                                f"restricted module access: "
                                f"{node.func.value.id}")
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id == "__builtins__":
                            violations.append("__builtins__ modification")
            if violations:
                for v in violations:
                    logger.warning("Security violation: %s", v)
                return False
            return True
        except SyntaxError as e:
            logger.warning("Validation failed - syntax error: %s", e)
            return False
        except Exception as e:  # noqa: BLE001
            logger.error("Unexpected validation error: %s", e)
            return False

    # --- governance veto seam (Level-3, TIGHT) --------------------------------

    def _resolve_governance_validator(self):
        """Lazy organ resolution shared by enforce + shadow paths."""
        validator = getattr(self, "governance_validator", None)
        if validator is None:
            try:
                from self_governance_v5.operation_validator import (
                    OperationValidator,
                )
                validator = OperationValidator()
                self.governance_validator = validator
            except Exception as e:  # organ unavailable -> fail-open
                logger.warning("Governance organ unavailable (fail-open): %s", e)
                return None
        return validator

    def _governance_veto(self, code: str):
        """Return a refusal dict when governance vetoes `code`, else None.

        Fail-open discipline: unset gate, missing organ, or organ exception
        all mean 'no veto' — the seam may only ever ADD safety, never become
        a new single point of failure in front of execution.
        """
        if os.environ.get("DIANA_GOVERNANCE_ENFORCE") != "1":
            # Shadow mode (2026-12-25): observe-only. Consult the organ,
            # record would-be vetoes (provenance='governance-shadow'),
            # NEVER refuse. This is the data source for lee's enforce-flip
            # decision — same SHADOW->enforce precedent as every organ.
            if os.environ.get("DIANA_GOVERNANCE_SHADOW") == "1":
                validator = self._resolve_governance_validator()
                if validator is None:
                    return None
                try:
                    verdict = validator.evaluate_operation(
                        {"type": "sandbox_execution", "command": code})
                except Exception as e:
                    logger.warning("Governance shadow consult failed: %s", e)
                    return None
                if not verdict.get("operation_approved", True):
                    logger.info("GOVERNANCE SHADOW: would veto: %.120s",
                                code.replace("\n", " "))
                    self._record_veto(code, verdict,
                                      provenance="governance-shadow")
                return None
            return None
        validator = self._resolve_governance_validator()
        if validator is None:
            return None
        try:
            verdict = validator.evaluate_operation(
                {"type": "sandbox_execution", "command": code})
        except Exception as e:
            logger.warning("Governance organ failure (fail-open): %s", e)
            return None
        if verdict.get("operation_approved", True):
            return None
        logger.warning("GOVERNANCE VETO: sandbox execution refused: %.120s",
                       code.replace("\n", " "))
        self._record_veto(code, verdict)
        return {
            "success": False,
            "governance_veto": True,
            "requires_human_review": bool(
                verdict.get("requires_human_review")),
            "error": ("Refused by governance veto: operation did not pass "
                      "validation. Nothing was executed."),
            "violations": verdict.get("violations", []),
        }

    def _record_veto(self, code: str, verdict: dict,
                     provenance: str = "governance-veto") -> None:
        """Hash-chained receipt into the outcome ledger.

        provenance is what the bus digest greps for ('governance-veto' for
        real vetoes, 'governance-shadow' for would-be vetoes under shadow).
        label_source='external' — a verdict is an external verdict on the op,
        never one of Diana's self-grades; honest-data discipline holds.
        Receipt failure never reopens the gate: the refusal already stands.
        """
        try:
            import time as _time
            from outcome_ledger import OutcomeLedger, OutcomeRecord
            path = os.environ.get(
                "DIANA_LEDGER_PATH",
                os.path.expanduser("~/.diana_v3/ledger/outcomes.jsonl"))
            ledger = OutcomeLedger(path, shadow=True)
            ledger.record(OutcomeRecord(
                task_id=f"sandbox-veto-{uuid.uuid4().hex[:12]}",
                engine="governance",
                task_type="sandbox_execution",
                operation=code,
                timestamp=_time.time(),
                success=False,
                quality=0.0,
                provenance=provenance,
                label_source="external",
                notes=json.dumps(verdict.get("violations", []),
                                 sort_keys=True)[:500],
            ))
        except Exception as e:  # noqa: BLE001 — receipt is best-effort
            logger.error("Veto receipt failed (refusal still stands): %s", e)

    # --- execution ----------------------------------------------------------

    def run_safe(self, code: str, environment: dict = None,
                 timeout: int = None) -> dict:
        """Execute code. Local box for single expressions; container for
        anything else; clear refusal when no container exists.

        Level-3 governance seam (TIGHT, lee 2026-12-25): the veto gates
        THIS entry — everything executable funnels through run_safe.
        Env-gated DIANA_GOVERNANCE_ENFORCE=1; fail-open on organ failure.
        """
        if timeout is None:
            timeout = self.timeout

        veto = self._governance_veto(code)
        if veto is not None:
            return veto

        # Local restricted path: single pure expression (donor rule).
        if (len(code.strip().split("\n")) == 1
                and not any(k in code for k in ("import", "exec", "eval"))):
            return self._run_local(code, timeout)

        # Container path.
        if not self.container_available:
            return {
                "success": False,
                "error": ("Refused: this code requires the container "
                          "backend and no Docker daemon is available. "
                          "Nothing was executed."),
            }
        return self._run_container(code, environment, timeout)

    def _run_local(self, code: str, timeout: int) -> dict:
        manager = multiprocessing.Manager()
        return_queue = manager.Queue()
        process = multiprocessing.Process(
            target=sandbox_worker, args=(code, return_queue))
        try:
            process.start()
            process.join(timeout)
            if process.is_alive():
                process.terminate()
                process.join()
                return {"success": False, "error": "Execution timed out"}
        finally:
            pass  # manager is shut down below, after the queue is drained
        if return_queue.empty():
            manager.shutdown()
            return {"success": False,
                    "error": "Worker produced no result (crashed?)"}
        status, result = return_queue.get()
        manager.shutdown()
        if status == "success":
            return {"success": True, "output": str(result)}
        return {"success": False, "error": result}

    def _run_container(self, code: str, environment: dict,
                       timeout: int) -> dict:
        """Container execution. Unlike the donor, this is NOT routed
        through validate_code (donor bug #1): the container IS the gate."""
        name = f"{self.container_prefix}{uuid.uuid4().hex[:8]}"
        try:
            container = self._client.containers.run(
                image="python:3.12-slim",
                command=["python", "-c", code],
                name=name,
                environment=environment or {},
                cpu_quota=self.config["security"]["sandbox"]["cpu_quota"],
                mem_limit=self.max_memory,
                network_disabled=self.network_disabled,
                read_only=self.readonly_filesystem,
                security_opt=["no-new-privileges"],
                cap_drop=["ALL"],
                tmpfs={"/tmp": "size=64M,noexec,nosuid,nodev"},
                detach=True,
            )
            try:
                result = container.wait(timeout=timeout)
                output = container.logs().decode("utf-8")
                ok = result["StatusCode"] == 0
                return {"success": ok, "output": output,
                        "error": "" if ok else "Execution failed"}
            finally:
                try:
                    container.remove(force=True)
                except Exception as e:
                    logger.warning("Container cleanup: %s", e)
        except Exception as e:  # noqa: BLE001
            logger.error("Sandbox execution error: %s", e)
            return {"success": False, "error": str(e)}

    def execute(self, command: str, environment: dict = None) -> dict:
        """Shell command — container-only, fail-closed locally."""
        code = (
            "import subprocess, sys\n"
            f"r = subprocess.run({command!r}, shell=True, "
            "capture_output=True, text=True)\n"
            "print(r.stdout)\n"
            "if r.stderr:\n"
            "    print('ERROR:', r.stderr, file=sys.stderr)\n"
            "sys.exit(r.returncode)\n"
        )
        return self.run_safe(code, environment)

    # --- audit log ----------------------------------------------------------

    @staticmethod
    def _default_db_path() -> Path:
        d = Path(os.path.expanduser("~/.diana_v3/ledger"))
        d.mkdir(parents=True, exist_ok=True)
        return d / "sandbox_execution.db"

    def log_execution(self, command: str, result: dict,
                      db_config: dict = None) -> bool:
        db_path = (db_config or {}).get(
            "database") or self._default_db_path()
        try:
            conn = sqlite3.connect(str(db_path))
            conn.execute(
                """CREATE TABLE IF NOT EXISTS execution_log (
                       id INTEGER PRIMARY KEY AUTOINCREMENT,
                       command TEXT, success INTEGER,
                       output TEXT, error TEXT,
                       timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
            conn.execute(
                "INSERT INTO execution_log (command, success, output, "
                "error) VALUES (?, ?, ?, ?)",
                (command, 1 if result.get("success") else 0,
                 result.get("output", ""), result.get("error", "")))
            conn.commit()
            conn.close()
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Execution logging failed: %s", e)
            return False

    def get_execution_logs(self, limit: int = 100,
                           db_config: dict = None) -> list:
        db_path = (db_config or {}).get(
            "database") or self._default_db_path()
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM execution_log ORDER BY timestamp DESC "
                "LIMIT ?", (limit,)).fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except Exception as e:  # noqa: BLE001
            logger.error("Log retrieval failed: %s", e)
            return []


def pending_human_review(ledger_path: str = None) -> list:
    """Governance-veto rows awaiting a human verdict — the bus digest reads this.

    Every veto is review-worthy by definition: she refused the op, a human
    confirms or overrules. Reader only — never mutates the chain.
    """
    path = ledger_path or os.environ.get(
        "DIANA_LEDGER_PATH",
        os.path.expanduser("~/.diana_v3/ledger/outcomes.jsonl"))
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()
                    and json.loads(line).get("provenance") == "governance-veto"]
    except FileNotFoundError:
        return []
    except Exception as e:  # noqa: BLE001 — digest reader must never throw up
        logger.error("pending_human_review read failed: %s", e)
        return []
