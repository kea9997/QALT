"""Request-local controller for the fused Glimmer verifier."""


class DraftPolicy:
    """Charge a tree round for its anchor too, not just accepted proposals.

    The G16 target takes about 24ms/step vs 29ms/tree. Probe the target
    only at very low yields, then compare measured costs on this request.
    """

    def __init__(self):
        self.pauses = self.paused_steps = self.left = 0
        self.target_cost = 0.0
        self.delay = 8
        self._reset()

    def _reset(self):
        self.rounds = self.hits = 0
        self.elapsed = 0.0

    def verified(self, accepted, seconds, remaining, boundary=False):
        if boundary:
            self.delay = 8
            self._reset()
            return
        self.rounds += 1
        self.hits += accepted
        self.elapsed += seconds
        # Never turn off on a single miss or a slow graph capture.
        if self.hits >= 2:
            self.delay = 8
            self._reset()
            return
        # High-entropy sampling can reject eight proposals in a row even
        # when the tree still wins over a longer interval.
        window = 8 if self.delay > 8 else 16
        if self.rounds < window:
            return
        tokens = self.rounds + self.hits
        # Until the first target cost sample, only probe on zero acceptance.
        slow = (
            self.elapsed > 1.05 * self.target_cost * tokens
            if self.target_cost
            else self.hits == 0
        )
        if slow and remaining >= 12:
            self.left = self.delay
            self.pauses += 1
            self.delay = min(32, self.delay * 2)
        else:
            self.delay = 8
        self._reset()

    def target(self, seconds, boundary=False):
        self.paused_steps += 1
        # Skip cold graph capture. Do not time streaming or client callbacks.
        if self.paused_steps > 1 and seconds > 0:
            self.target_cost = (
                self.target_cost * 0.75 + seconds * 0.25
                if self.target_cost
                else seconds
            )
        self.left -= 1
        if boundary:
            self.left = 0
            self.delay = 8
        return self.left == 0
