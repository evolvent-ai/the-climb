"""Short-time diagnostics from the previous endpoint of the current case."""

from dataclasses import dataclass
from math import acos
from statistics import median


@dataclass
class Dynamics:
    model: str
    group: str
    length: int
    dt: float
    first_output: int = 0
    wall: bool = False
    field: float | None = None

    def observe(self, stats):
        """The worker calls the estimator before advancing any identity."""
        n = stats["macro_index"]
        mean = stats["running_mean"]
        if n == 1:
            # At t = 0 a domain wall has opposite end spins and a small
            # staggered moment. XXX exposes the two half-chain averages.
            if self.model == "tfim":
                self.wall = mean[-5] < 0 and abs(mean[-1]) < 0.5
            else:
                self.wall = mean[-2] > 0.5 and mean[-1] < -0.5
        elif self.model == "tfim" and n == self.first_output + 1:
            self.field = self._rotation_rate(mean, stats["running_var"])

    def _rotation_rate(self, mean, variance):
        """Estimate the transverse rotation rate from low-variance Z handles."""
        length = self.length
        mid = length // 2
        sites = sorted({0, length // 4, mid - 1, mid, 3 * length // 4, length - 1})
        t = self.first_output * self.dt
        samples = []
        # The public TFIM observables list the X block before the Z block.
        for index, site in enumerate(sites, start=len(sites)):
            # For J = 1, the squared longitudinal field of the initial
            # neighbours is 1 at an edge, 0 across a wall, and 4 elsewhere.
            z2 = 4
            if site in (0, length - 1):
                z2 = 1
            elif self.wall and site in (mid - 1, mid):
                z2 = 0
            # A short-time spin rotation gives acos(|Z|)/(2t) =
            # g (1 - z2*t^2/6) + O(t^4) in the coherent limit.
            angle = acos(min(1.0, abs(mean[index])))
            rate = angle / (2 * t) * (1 + z2 * t * t / 6)
            samples.append((variance[index], rate))
        quiet = [rate for var, rate in samples if var <= 1e-6]
        return median(quiet) if quiet else min(samples)[1]


# All macro contexts arrive before the first estimator call, one case per process.
current: Dynamics | None = None


def begin_macro(ctx):
    global current
    n = ctx["macro_index"]
    if n == 0:
        current = Dynamics(ctx["model"], ctx["case_group"], ctx["L"], ctx["dt"])
    elif ctx["is_output_step"] and not current.first_output:
        current.first_output = n
