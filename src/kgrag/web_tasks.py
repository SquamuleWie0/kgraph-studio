"""Durable task records for the local Web console."""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable


class TaskCancelled(Exception):
    """Raised when a persisted cancellation request is observed."""


class TaskStore:
    _TASK_ID = re.compile(r"^[0-9]{10}-[0-9a-f]{8}$")

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.runners: dict[str, Callable[[dict[str, Any], Callable[..., None]], dict[str, Any]]] = {}

    def _record(self, task_id: str) -> Path:
        self._validate_id(task_id)
        return self.root / f"{task_id}.json"

    def _events(self, task_id: str) -> Path:
        self._validate_id(task_id)
        return self.root / f"{task_id}.jsonl"

    @classmethod
    def _validate_id(cls, task_id: str) -> None:
        if not cls._TASK_ID.fullmatch(task_id):
            raise ValueError("invalid task id")

    def create(self, kind: str, payload: dict[str, Any], estimate: dict[str, Any],
               auto_run_free: bool = False, dedupe_key: str = "",
               owner: str = "local") -> dict[str, Any]:
        with self._lock:
            if dedupe_key:
                active = {"proposed", "queued", "running", "interrupted"}
                for existing in self.list():
                    same_workspace_graph = (
                        existing.get("kind") == "build_graph" and
                        existing.get("payload", {}).get("workspace") == payload.get("workspace"))
                    if ((existing.get("dedupeKey") == dedupe_key or same_workspace_graph) and
                            existing.get("state") in active and
                            (not existing.get("cancelRequested") or
                             existing.get("state") in {"queued", "running"})):
                        raise ValueError(f"同一资料库已有建图任务（{existing['id']}，{existing['state']}）")
            task_id = f"{int(time.time())}-{secrets.token_hex(4)}"
            no_paid_calls = (estimate.get("freeModel") is True or estimate.get("remoteCalls") == 0)
            state = "queued" if auto_run_free and no_paid_calls else "proposed"
            task = {
                "id": task_id, "kind": kind, "state": state, "payload": payload,
                "estimate": estimate, "owner": owner,
                "confirmationToken": secrets.token_hex(3).upper(),
                "createdAt": time.time(), "updatedAt": time.time(), "progress": 0,
            }
            if dedupe_key:
                task["dedupeKey"] = dedupe_key
            self.save(task)
        if state == "queued":
            task.pop("confirmationToken", None)
            self.save(task)
            self.event(task_id, "queued", message="免费模型任务已自动进入后台队列")
            threading.Thread(target=self._run, args=(task_id,), daemon=True).start()
        else:
            self.event(task_id, "proposed", message="费用估算已生成，等待确认")
        return task

    def load(self, task_id: str) -> dict[str, Any]:
        return json.loads(self._record(task_id).read_text(encoding="utf-8"))

    def save(self, task: dict[str, Any]) -> None:
        task["updatedAt"] = time.time()
        path = self._record(task["id"])
        temporary = path.with_suffix(".tmp")
        with self._lock:
            temporary.write_text(json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)

    def event(self, task_id: str, event: str, **fields: Any) -> None:
        row = {"ts": time.time(), "event": event, **fields}
        with self._lock, self._events(task_id).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def list(self, owner: str | None = None) -> list[dict[str, Any]]:
        tasks = []
        for path in self.root.glob("*.json"):
            try:
                task = json.loads(path.read_text(encoding="utf-8"))
                if (owner is None or task.get("owner") == owner or
                        (owner == "local" and "owner" not in task)):
                    tasks.append(task)
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(tasks, key=lambda item: item.get("createdAt", 0), reverse=True)

    def events(self, task_id: str) -> list[dict[str, Any]]:
        path = self._events(task_id)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def recover(self) -> int:
        changed = 0
        for task in self.list():
            if task.get("state") in {"interrupted", "queued", "running"} and task.get("cancelRequested"):
                task.update(state="cancelled", error="任务已取消；已完成缓存保留")
                self.save(task)
                self.event(task["id"], "cancelled", message=task["error"])
                changed += 1
                continue
            if task.get("state") in {"queued", "running"}:
                task["state"] = "interrupted"
                task["error"] = "服务重启时任务尚未完成，可从缓存恢复"
                self.save(task)
                self.event(task["id"], "interrupted", message=task["error"])
                changed += 1
        return changed

    def register(self, kind: str, runner: Callable) -> None:
        self.runners[kind] = runner

    def confirm(self, task_id: str, token: str) -> dict[str, Any]:
        # Claim the proposal while holding the store lock so two simultaneous
        # confirmations can never launch the same paid task twice.
        with self._lock:
            task = self.load(task_id)
            if task["state"] != "proposed":
                raise ValueError(f"task is already {task['state']}")
            if not secrets.compare_digest(str(token).strip().upper(), task["confirmationToken"]):
                raise ValueError("confirmation token does not match")
            task.pop("confirmationToken", None)
            task["state"] = "queued"
            self.save(task)
            self.event(task_id, "queued", message="任务已进入队列")
        threading.Thread(target=self._run, args=(task_id,), daemon=True).start()
        return task

    def resume(self, task_id: str) -> dict[str, Any]:
        # Claim the interrupted task atomically for the same reason confirm()
        # claims a proposal: concurrent requests must launch it only once.
        with self._lock:
            task = self.load(task_id)
            if task["state"] not in {"interrupted", "failed"}:
                raise ValueError("only interrupted or failed tasks can be resumed")
            if task.get("kind") == "build_graph":
                workspace = task.get("payload", {}).get("workspace")
                for existing in self.list():
                    if (existing["id"] != task_id and existing.get("kind") == "build_graph" and
                            existing.get("payload", {}).get("workspace") == workspace and
                            existing.get("state") in {"proposed", "queued", "running", "interrupted"} and
                            (not existing.get("cancelRequested") or
                             existing.get("state") in {"queued", "running"})):
                        raise ValueError(f"同一资料库已有建图任务（{existing['id']}，{existing['state']}）")
                task.setdefault("dedupeKey", f"build_graph:{workspace}")
            task["state"] = "queued"
            task.pop("error", None)
            task.pop("cancelRequested", None)
            self.save(task)
            self.event(task_id, "queued", message="任务从已有缓存恢复")
        threading.Thread(target=self._run, args=(task_id,), daemon=True).start()
        return task

    def cancel(self, task_id: str) -> dict[str, Any]:
        """Persist a cancellation request; runners observe it at checkpoints."""
        with self._lock:
            task = self.load(task_id)
            if task["state"] == "proposed":
                task["state"] = "cancelled"
                task.pop("confirmationToken", None)
            elif task["state"] in {"queued", "running"}:
                task["cancelRequested"] = True
            else:
                raise ValueError(f"task is already {task['state']}")
            self.save(task)
            self.event(task_id, "cancel_requested", message="已请求取消任务")
            return task

    def _run(self, task_id: str) -> None:
        with self._lock:
            task = self.load(task_id)
            if task["state"] != "queued":
                return
            if task.get("cancelRequested"):
                task.update(state="cancelled", error="任务已取消；尚未开始执行")
                self.save(task)
                self.event(task_id, "cancelled", message=task["error"])
                return
            runner = self.runners.get(task["kind"])
            if runner is None:
                task.update(state="failed", error=f"no runner for {task['kind']}")
                self.save(task)
                return
            task.update(state="running", startedAt=time.time())
            self.save(task)
            self.event(task_id, "running", message="任务开始执行")

        def progress(event: str, **fields: Any) -> None:
            with self._lock:
                check_cancel()
                current = self.load(task_id)
                if "progress" in fields:
                    current["progress"] = fields["progress"]
                if "usage" in fields:
                    current["usage"] = fields["usage"]
                self.save(current)
                self.event(task_id, event, **fields)

        def check_cancel() -> None:
            current = self.load(task_id)
            if current.get("cancelRequested"):
                raise TaskCancelled("任务已被用户取消；已完成缓存保留，尚未发送的批次已停止")

        progress.check_cancel = check_cancel  # type: ignore[attr-defined]

        try:
            check_cancel()
            result = runner(task, progress)
            with self._lock:
                check_cancel()
                task = self.load(task_id)
                task.update(state="completed", progress=100, result=result, completedAt=time.time())
                self.save(task)
                self.event(task_id, "completed", message="任务已完成", result=result)
        except TaskCancelled as exc:
            task = self.load(task_id)
            task.update(state="cancelled", error=str(exc), completedAt=time.time())
            self.save(task)
            self.event(task_id, "cancelled", message=str(exc))
        except Exception as exc:
            task = self.load(task_id)
            task.update(state="failed", error=f"{type(exc).__name__}: {exc}")
            self.save(task)
            self.event(task_id, "failed", message=task["error"])
