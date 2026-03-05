from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from collections import deque, Counter

ACTION_ID2NAME = {
    0: "STOP",
    1: "FORWARD",
    2: "LEFT",
    3: "RIGHT",
}

def _safe_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default

def _metrics_to_dict(metrics: Any) -> Optional[Dict[str, Any]]:
    """
    兼容 habitat 的 Metrics 对象 / OrderedDict / dict。
    你之前打印过 metrics.keys()，所以这里尽量安全地转成 dict。
    """
    if metrics is None:
        return None
    if isinstance(metrics, dict):
        return metrics
    # habitat.core.embodied_task.Metrics 可能支持 items()/keys()
    try:
        return dict(metrics)
    except Exception:
        try:
            return {k: metrics[k] for k in metrics.keys()}
        except Exception:
            return None

@dataclass
class StepRecord:
    t: int
    teacher: Optional[int]
    pred: int
    teacher_name: str
    pred_name: str
    acc: float
    loss: float
    dist: Optional[float]

@dataclass
class PrettyLogger:
    print_every_steps: int = 50
    max_episode_steps_to_print: int = 40
    acc_window: int = 200
    dist_near_thresh: float = 2.0

    _acc_buf: deque = field(default_factory=lambda: deque(maxlen=200))
    _loss_buf: deque = field(default_factory=lambda: deque(maxlen=200))
    _teacher_hist: Counter = field(default_factory=Counter)
    _pred_hist: Counter = field(default_factory=Counter)

    _episode_records: List[StepRecord] = field(default_factory=list)
    _episode_instruction: str = ""
    _episode_index: int = 0
    _step_in_episode: int = 0

    _near_total: int = 0
    _near_stop: int = 0
    _far_total: int = 0
    _far_stop: int = 0

    def on_episode_start(self, wrapped_reset: Dict[str, Any], episode_index: int):
        self._episode_index = episode_index
        self._step_in_episode = 0
        self._episode_records.clear()

        self._near_total = self._near_stop = 0
        self._far_total = self._far_stop = 0

        instr = wrapped_reset.get("instruction", "")
        self._episode_instruction = instr if isinstance(instr, str) else str(instr)

        print("\n" + "=" * 92)
        print(f"[EP START] ep={episode_index:04d}")
        print("instruction:", self._episode_instruction)
        print("=" * 92)

    def on_step(
        self,
        global_step: int,
        wrapped: Dict[str, Any],
        pred_action: int,
        loss: float,
        done: bool,
        metrics: Any = None,
    ):
        self._step_in_episode += 1
        t = self._step_in_episode

        teacher_action = wrapped.get("teacher_action", None)
        if teacher_action is None:
            teacher_int = None
        else:
            try:
                teacher_int = int(teacher_action)
            except Exception:
                teacher_int = None

        pred_int = int(pred_action)

        # acc (step-level)
        acc = 0.0
        if teacher_int is not None and teacher_int >= 0:
            acc = 1.0 if pred_int == teacher_int else 0.0

        self._acc_buf.append(acc)
        self._loss_buf.append(float(loss))

        if teacher_int is not None and teacher_int >= 0:
            self._teacher_hist[teacher_int] += 1
        self._pred_hist[pred_int] += 1

        m = _metrics_to_dict(metrics)
        dist = None
        if m is not None:
            dist = _safe_float(m.get("distance_to_goal", None))

        # near/far stop rates
        if dist is not None:
            if dist < self.dist_near_thresh:
                self._near_total += 1
                if pred_int == 0:
                    self._near_stop += 1
            else:
                self._far_total += 1
                if pred_int == 0:
                    self._far_stop += 1

        teacher_name = ACTION_ID2NAME.get(teacher_int, str(teacher_int)) if teacher_int is not None else "None"
        pred_name = ACTION_ID2NAME.get(pred_int, str(pred_int))

        self._episode_records.append(
            StepRecord(
                t=t,
                teacher=teacher_int,
                pred=pred_int,
                teacher_name=teacher_name,
                pred_name=pred_name,
                acc=acc,
                loss=float(loss),
                dist=dist,
            )
        )

        # periodic story print
        if global_step % self.print_every_steps == 0 or done:
            avg_acc = sum(self._acc_buf) / max(1, len(self._acc_buf))
            avg_loss = sum(self._loss_buf) / max(1, len(self._loss_buf))
            dist_str = f"{dist:.3f}" if dist is not None else "NA"

            print(
                f"[Step {global_step:05d}] ep={self._episode_index:04d}:{t:03d} | "
                f"loss={loss:.4f} (avg{self.acc_window}={avg_loss:.4f}) | "
                f"acc={acc:.1f} (avg{self.acc_window}={avg_acc:.3f}) | "
                f"pred={pred_name} | teacher={teacher_name} | "
                f"dist={dist_str} | done={done}"
            )

            if done and m is not None:
                print(
                    "  metrics:",
                    f"success={m.get('success', None)}",
                    f"spl={m.get('spl', None)}",
                    f"oracle_success={m.get('oracle_success', None)}",
                )

    def on_episode_end(self, final_metrics: Any = None):
        m = _metrics_to_dict(final_metrics)
        print("\n" + "-" * 92)
        print(f"[EP END] ep={self._episode_index:04d} steps={len(self._episode_records)}")
        if m is not None:
            print(
                "final metrics:",
                f"success={m.get('success', None)}",
                f"spl={m.get('spl', None)}",
                f"dist={m.get('distance_to_goal', None)}",
                f"oracle_success={m.get('oracle_success', None)}",
                f"distance_to_goal={m.get('distance_to_goal', None)}",
                f"oracle_navigation_error={m.get('oracle_navigation_error', None)}",
            )

        near_rate = self._near_stop / max(1, self._near_total)
        far_rate = self._far_stop / max(1, self._far_total)
        print(f"stop_near_goal_rate(dist<{self.dist_near_thresh})={near_rate:.3f} | stop_far_goal_rate={far_rate:.3f}")

        def _dist(counter: Counter):
            s = sum(counter.values())
            out = {}
            for k in sorted(counter.keys()):
                out[ACTION_ID2NAME.get(k, str(k))] = (counter[k] / s) if s > 0 else 0.0
            return out

        print("teacher_action_dist:", _dist(self._teacher_hist))
        print("pred_action_dist   :", _dist(self._pred_hist))

        # step table
        print("-" * 92)
        print(f"{'t':>3} | {'teacher':>8} | {'pred':>8} | {'acc':>3} | {'loss':>8} | {'dist':>8}")
        print("-" * 92)

        rows = self._episode_records[: self.max_episode_steps_to_print]
        for r in rows:
            dist = f"{r.dist:.3f}" if r.dist is not None else "NA"
            print(f"{r.t:3d} | {r.teacher_name:>8} | {r.pred_name:>8} | {int(r.acc):3d} | {r.loss:8.4f} | {dist:>8}")

        if len(self._episode_records) > len(rows):
            print(f"... ({len(self._episode_records)} steps total, showing first {len(rows)})")
        print("-" * 92)