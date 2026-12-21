"""The stop rule of the world-model ensemble (experiments 27 and 33). No torch: it is used identically by the exam
(latent.py, decision by decision) and by the trace analysis (experiments/33_latent_stop/choose.py).

At each decision the ensemble gives two pieces of data about the command it has chosen:
  score      what the models expect to gain with it (mean over the models)
  n_collision  how many models imagine that, issuing it and then following their policy, the episode ends in a
            collision within what they imagine (5 s)

  veto=u       at the first decision, does not start if the score is below u                   (experiment 27)
  abort=u     afterwards, gives up if the score is below u...                                  (experiment 27)
  persists=k   ...for k consecutive decisions (1 = as soon as it drops, the usual behaviour)    (experiment 33)
  collision=m     stops if at least m models imagine a collision...                                (experiment 33)
  crash_k=k   ...for k consecutive decisions; at the first decision it counts as not starting
"""
from __future__ import annotations

CONTINUE, NO_START, ABANDON = 0, 1, 2


class StopRule:
    def __init__(self, veto: float | None = None, abort: float | None = None, persists: int = 1, collision: int = 0,
                 crash_k: int = 1):
        assert persists >= 1 and crash_k >= 1 and collision >= 0, (persists, collision, crash_k)
        self.veto, self.abort, self.persists = veto, abort, int(persists)
        self.collision, self.crash_k = int(collision), int(crash_k)
        self.reset()

    @property
    def active_(self) -> bool:
        return self.veto is not None or self.abort is not None or self.collision > 0

    def reset(self) -> None:
        self._low, self._ch = 0, 0

    def decide(self, t0: bool, score: float, n_collision: int = 0) -> int:
        """What to do at this decision. It must be called at every decision, in order, after reset() at the start of the episode."""
        self._low = self._low + 1 if (self.abort is not None and score < self.abort) else 0
        self._ch = self._ch + 1 if (self.collision > 0 and n_collision >= self.collision) else 0
        if t0 and self.veto is not None and score < self.veto:
            return NO_START
        if not t0 and self.abort is not None and self._low >= self.persists:
            return ABANDON
        if self.collision > 0 and self._ch >= self.crash_k:
            return NO_START if t0 else ABANDON
        return CONTINUE


def first_trigger(rule: StopRule, scores, collisions) -> tuple[int, int]:
    """On the trace of an episode driven WITHOUT the rule: (decision at which the rule would have stopped, -1 if
    none; what it would have done). Up to that decision the episode with the rule is identical to the recorded one."""
    rule.reset()
    for i, (v, c) in enumerate(zip(scores, collisions)):
        d = rule.decide(i == 0, float(v), int(c))
        if d:
            return i, d
    return -1, CONTINUE
