"""The fixed trajectory-MPS worker: the only process that owns tensors.

The worker holds every case-dependent MPS, issues every kernel call, consumes
every random number and emits every prediction. A policy can only answer the
four scheduling questions defined in :mod:`oqmd.plans`; it never receives a
tensor, a handle, or a result channel.

Legal primitives per scope (durations are frozen):

===================  =========================================================
``C`` coherent       one updater trace over the full macro step ``dt``
``D`` dissipation    ``exp(-tau_D * D_plan)`` on every site, ``tau_D`` fixed by
                     the scope (``dt`` primary, ``dt/2`` init and transient)
``S`` decision       one reserved RNG triple; event probability is the exact
                     no-jump weight ``1 - <psi| K^dag K |psi>`` over the scope's
                     dissipative horizon, never ``lambda*dt``
===================  =========================================================

Scopes:

* non-sampling: every endpoint ``n`` runs ``C, D, S`` in ``primary_order``;
* sampling (second-order): an initialisation scope ``D(dt/2), S`` at ``t=0``,
  no primary advance at ``n=1``, one primary scope per endpoint from ``n>=2``,
  and at every requested output endpoint a transient branch
  ``C(dt), D(dt/2), S`` in ``transient_order`` that is observed and destroyed.

Estimators are applied to all identities of a decision at once:

    prediction_p = mean_j [ Y_{j,p}
                            + sum_{e in A_n, CV selected} beta_{e,o} * m_{j,e} ]

with ``m_{j,e} = I_{j,e} - p_{j,e}`` predictable-weighted, hence mean-zero, so
control variates never move the expectation. ``RAO_BLACKWELL_CHANNEL`` replaces
``Y_{j,p}`` on the terminal transient decision by the exact conditional average
``sum_a p_a Y_a`` over the frozen channel law; it still consumes and discards
the reserved triple and creates no new path.
"""
from __future__ import annotations

import numpy as np

from .channels import pauli_decomposition
from .channels import SiteRegistry
from .mps import MPS, _lq_right
from .mpo import build_mpo
from .observables import evaluate
from .plans import (PlanError, validate_estimator, validate_macro_plan,
                    validate_unravelling, validate_updater)
from .rng import INIT_SLOT, n_slots_for, primary_slot, resolve_table, transient_slot
from .updaters import coherent


def new_meter():
    return {
        "coherent_calls": 0, "dissipation_calls": 0, "decision_calls": 0,
        "observations": 0, "rb_evaluations": 0, "transient_branches": 0,
        "lanczos_iters": 0, "local_solves": 0, "splits": 0,
        "two_site_visits": 0, "one_site_visits": 0,
        "discarded_sq": 0.0, "max_discarded_sq": 0.0, "max_bond": 1,
        "jumps": 0, "policy_calls": 0, "cv_decisions": 0, "rb_decisions": 0,
    }


class WorkViolation(RuntimeError):
    """The submission left the legal trajectory-MPS family."""


class CaseRunner:
    """Propagate one case's 128 identities and assemble its predictions."""

    def __init__(self, case, policy, chi_max, label, meter):
        self.case = case
        self.policy = policy
        self.chi_max = int(chi_max)
        self.label = label
        self.meter = meter
        self.length = int(case["L"])
        self.dt = float(case["dt"])
        self.n_steps = int(round(float(case["T"]) / self.dt))
        self.out_every = int(round(float(case["output_dt"]) / self.dt))
        self.n_identities = int(case["n_identities"])
        self.observables = case["observables"]
        self.n_obs = len(self.observables)
        self.mpo = build_mpo(case["model"], self.length, case["params"])
        self.registry = SiteRegistry(case["noise"], self.length)
        self.central_bond = self.length // 2 - 1
        self.init_bits = case["init_bits"]
        self.output_steps = list(range(0, self.n_steps + 1, self.out_every))
        self.times = [round(n * self.dt, 10) for n in self.output_steps]
        self.want_schmidt = bool(getattr(policy, "want_schmidt", False))
        if self.n_identities <= 0 or self.n_identities % 2 != 0:
            raise ValueError("n_identities must be a positive even number")
        self.meter.setdefault("bond_discarded", [0.0] * max(1, self.length - 1))

    # --- observation ------------------------------------------------------
    def _observe(self, state):
        ex, ey, ez, pair = state.local_expectations(self.central_bond)
        self.meter["observations"] += 1
        return evaluate(self.observables, ex, ey, ez, pair)

    # --- diagnostics handed to the policy ---------------------------------
    def _bond_spectra(self, state):
        tensors = list(state.tensors)
        for i in range(state.center, 0, -1):
            lmat, q = _lq_right(tensors[i])
            tensors[i] = q
            tensors[i - 1] = np.tensordot(tensors[i - 1], lmat, axes=(2, 0))
        spectra = []
        for i in range(self.length - 1):
            dl, d, dr = tensors[i].shape
            u, s, vh = np.linalg.svd(tensors[i].reshape(dl * d, dr),
                                     full_matrices=False)
            total = float(np.linalg.norm(s))
            spectra.append([float(x / total) for x in s] if total > 0 else [1.0])
            tensors[i] = u.reshape(dl, d, -1)
            tensors[i + 1] = np.tensordot(s[:, None] * vh, tensors[i + 1],
                                          axes=(1, 0))
        return spectra

    def _sweep_stats(self, state, slot, stage, macro, direction):
        dims = state.bond_dims()
        bounds = [min(2 * state.tensors[b].shape[0],
                      2 * state.tensors[b + 1].shape[2])
                  for b in range(self.length - 1)]
        stats = {
            "slot": slot, "stage": stage, "macro_index": macro,
            "direction": direction, "bond_dims": dims,
            "rank_bound": bounds, "chi_max": self.chi_max,
            "last_discarded_sq": list(self.meter.get(
                "bond_discarded", [0.0] * max(1, self.length - 1))),
        }
        if self.want_schmidt:
            stats["schmidt"] = self._bond_spectra(state)
        return stats

    # --- primitives -------------------------------------------------------
    def _site_plans(self, slot, stage, macro):
        requests = [{"slot": slot, "stage": stage, "macro_index": macro,
                     "site": i, "channels": list(self.registry.channels)}
                    for i in range(self.length)]
        raw = self.policy.unravelling(requests)
        if not isinstance(raw, (list, tuple)) or len(raw) != self.length:
            raise PlanError("choose_unravelling must return one plan per site")
        plans = []
        for item in raw:
            plan = validate_unravelling(item)
            self.registry.validate_plan(plan)
            plans.append(plan)
        return plans

    def _dissipate(self, state, site_plans, tau):
        ops = [self.registry.decay_matrix(site_plans[i], tau)
               for i in range(self.length)]
        state.apply_site_ops(ops)
        state.recanonicalize(0)
        state.normalize()
        self.meter["dissipation_calls"] += 1

    def _event_probability(self, state, site_plans, tau):
        kk = []
        for i in range(self.length):
            k = self.registry.decay_matrix(site_plans[i], tau)
            kk.append(k.conj().T @ k)
        surv = float(np.real(state.product_expectation(kk)))
        return float(min(1.0, max(0.0, 1.0 - surv)))

    def _channel_weights(self, state, site_plans):
        """``(sites, ops, weights)`` with ``w = <psi| M^dag M |psi>`` per jump op."""
        ex, ey, ez, _ = state.local_expectations()
        sites, ops, weights = [], [], []
        for i in range(self.length):
            for m in self.registry.operators(site_plans[i]):
                c_i, c_x, c_y, c_z = pauli_decomposition(m.conj().T @ m)
                w = c_i + c_x * ex[i] + c_y * ey[i] + c_z * ez[i]
                sites.append(i)
                ops.append(m)
                weights.append(max(0.0, float(w)))
        return sites, ops, np.asarray(weights, dtype=np.float64)

    def _apply_jump(self, state, site, op):
        state.move_center(site)
        state.apply_one_site(op, site)
        if state.norm() <= 0.0:
            raise WorkViolation("a jump annihilated the state")
        state.normalize()
        state.move_center(0)
        self.meter["jumps"] += 1

    def _decide(self, state, site_plans, tau, triple):
        """Sample the scope's decision. Returns ``(indicator, p_event)``."""
        self.meter["decision_calls"] += 1
        p_event = self._event_probability(state, site_plans, tau)
        if triple[0] >= p_event:
            return 0.0, p_event
        sites, ops, weights = self._channel_weights(state, site_plans)
        total = float(weights.sum())
        if total <= 0.0:
            return 0.0, p_event
        target = float(triple[1]) * total
        cum = 0.0
        pick = len(weights) - 1
        for k, w in enumerate(weights):
            cum += w
            if target < cum:
                pick = k
                break
        self._apply_jump(state, sites[pick], ops[pick])
        return 1.0, p_event

    def _rao_blackwell(self, state, site_plans, tau):
        """Exact conditional average of the observable vector over the channel law."""
        p_event = self._event_probability(state, site_plans, tau)
        base = self._observe(state)
        if p_event <= 0.0:
            self.meter["rb_evaluations"] += 1
            return base
        sites, ops, weights = self._channel_weights(state, site_plans)
        total = float(weights.sum())
        if total <= 0.0:
            self.meter["rb_evaluations"] += 1
            return base
        acc = (1.0 - p_event) * base
        for site, op, w in zip(sites, ops, weights):
            if w <= 0.0:
                continue
            branch = state.copy()
            branch.move_center(site)
            branch.apply_one_site(op, site)
            if branch.norm() <= 0.0:
                continue
            branch.normalize()
            acc = acc + p_event * (w / total) * self._observe(branch)
            self.meter["rb_evaluations"] += 1
        return acc

    # --- one scope over all identities ------------------------------------
    def _run_scope(self, states, stage, order, tau_d, macro, plan, slot_index,
                   tables, cv_ledger, rb_allowed, last_y):
        """Run one scope for every identity. Returns ``(transient_cv, rb_values)``."""
        est = validate_estimator(
            self.policy.estimator(self._estimator_stats(stage, macro, last_y)),
            self.n_obs, rb_allowed)
        beta = np.asarray(est.get("beta", []), dtype=np.float64) \
            if est["kind"] == "MARTINGALE_CV" else None
        if beta is not None:
            self.meter["cv_decisions"] += 1
        use_rb = (est["kind"] == "RAO_BLACKWELL_CHANNEL")
        if use_rb:
            self.meter["rb_decisions"] += 1
        transient_cv = np.zeros((self.n_identities, self.n_obs)) \
            if (beta is not None and stage == "transient") else None
        rb_values = np.zeros((self.n_identities, self.n_obs)) if use_rb else None
        last_prim = order[-1]

        def _step_prim(j, prim, site_plans):
            state = states[j]
            if prim == "C":
                stats = self._sweep_stats(state, j, stage, macro,
                                          plan["direction"])
                updater = validate_updater(self.policy.updater(stats))
                coherent(state, self.mpo, self.dt, updater, plan["direction"],
                         self.chi_max, self.meter)
            elif prim == "D":
                self._dissipate(state, site_plans, tau_d)
            elif prim == "S":
                if use_rb and prim == last_prim:
                    rb_values[j] = self._rao_blackwell(state, site_plans, tau_d)
                    self.meter["decision_calls"] += 1
                else:
                    indicator, p_event = self._decide(state, site_plans, tau_d,
                                                      tables[j][slot_index])
                    if beta is not None:
                        m = indicator - p_event
                        if stage == "transient":
                            transient_cv[j] = beta * m
                        else:
                            cv_ledger[j] += beta * m

        # Coupled pairs (PAIR_CRN / PAIR_ANTITHETIC) share one event draw, so
        # advance both partners to S and commit both channel plans before
        # running S or exposing either partner's post-draw diagnostics.
        s_idx = order.index("S")
        pre, post = order[:s_idx], order[s_idx + 1:]
        step = 1 if plan["coupling"] == "INDEPENDENT" else 2
        for start in range(0, self.n_identities, step):
            group = range(start, start + step)
            group_plans = {}
            for j in group:
                site_plans = None
                for prim in pre:
                    if prim != "C" and site_plans is None:
                        site_plans = self._site_plans(j, stage, macro)
                    _step_prim(j, prim, site_plans)
                group_plans[j] = (
                    site_plans if site_plans is not None
                    else self._site_plans(j, stage, macro)
                )
            for j in group:
                _step_prim(j, "S", group_plans[j])
            for j in group:
                for prim in post:
                    _step_prim(j, prim, group_plans[j])
        return transient_cv, rb_values

    def _estimator_stats(self, stage, macro, last_y):
        # NOTE: this deliberately does NOT report the realised jump count. It
        # used to ("jumps_so_far"), and that was half of a scoring exploit:
        # differencing it across scopes yields how many identities jumped, which
        # -- against the reconstructible uniform table -- brackets the jump
        # probability and makes the next control-variate increment predictable,
        # turning MARTINGALE_CV.beta into a steerable offset on the predictions.
        # No legitimate estimator choice needs the realised randomness;
        # running_var is the statistic for sizing a control variate.
        stats = {"stage": stage, "macro_index": macro,
                 "n_handles": self.n_obs,
                 "n_identities": self.n_identities}
        if last_y is not None:
            stats["running_mean"] = [float(x) for x in last_y.mean(axis=0)]
            stats["running_var"] = [float(x) for x in last_y.var(axis=0, ddof=1)]
        else:
            stats["running_mean"] = [0.0] * self.n_obs
            stats["running_var"] = [0.0] * self.n_obs
        return stats

    # --- the case ---------------------------------------------------------
    def run(self):
        contexts = [{
            "case_group": self.case["group"], "model": self.case["model"],
            "L": self.length, "dt": self.dt, "chi_max": self.chi_max,
            "n_identities": self.n_identities, "n_macros": self.n_steps,
            "macro_index": n, "n_handles": self.n_obs,
            "is_output_step": (n % self.out_every == 0),
            "channels": list(self.registry.channels),
        } for n in range(self.n_steps + 1)]
        raw_plans = self.policy.macro_plans(contexts)
        if not isinstance(raw_plans, (list, tuple)) or len(raw_plans) != len(contexts):
            raise PlanError("plan_macro must return one MacroPlan per macro")
        plans = [validate_macro_plan(p) for p in raw_plans]
        use_sampling = plans[0]["use_sampling"]
        coupling = plans[0]["coupling"]
        for p in plans:  # frozen after step 0; later disagreements are ignored
            p["use_sampling"] = use_sampling
            p["coupling"] = coupling

        n_slots = n_slots_for(self.n_steps)
        tables = [resolve_table(self.label, self.case["id"], j, n_slots, coupling)
                  for j in range(self.n_identities)]
        states = [MPS.product_state(self.init_bits)
                  for _ in range(self.n_identities)]
        cv_ledger = np.zeros((self.n_identities, self.n_obs))
        preds = np.zeros((len(self.output_steps), self.n_obs))
        var_trace = [0.0] * len(self.output_steps)

        base = self._observe(states[0])
        preds[0] = base
        last_y = np.tile(base, (self.n_identities, 1))
        out_index = {n: k for k, n in enumerate(self.output_steps)}

        if use_sampling:
            self._run_scope(states, "init", "DS", 0.5 * self.dt, 0, plans[0],
                            INIT_SLOT, tables, cv_ledger, False, last_y)

        for n in range(1, self.n_steps + 1):
            plan = plans[n]
            if (not use_sampling) or n >= 2:
                self._run_scope(states, "primary", plan["primary_order"], self.dt,
                                n, plan, primary_slot(n), tables, cv_ledger,
                                False, last_y)
            if n not in out_index:
                continue
            if use_sampling:
                branches = [s.copy() for s in states]
                self.meter["transient_branches"] += len(branches)
                rb_ok = plan["transient_order"].endswith("S")
                transient_cv, rb_values = self._run_scope(
                    branches, "transient", plan["transient_order"],
                    0.5 * self.dt, n, plan, transient_slot(n), tables,
                    cv_ledger, rb_ok, last_y)
                if rb_values is not None:
                    y = rb_values
                else:
                    y = np.stack([self._observe(b) for b in branches])
                if transient_cv is not None:
                    y = y + transient_cv
            else:
                y = np.stack([self._observe(s) for s in states])
            last_y = y
            preds[out_index[n]] = (y + cv_ledger).mean(axis=0)
            var_trace[out_index[n]] = float(
                np.mean(np.var(y + cv_ledger, axis=0, ddof=1)))

        return {
            "path_variance": var_trace,
            "id": self.case["id"], "group": self.case["group"],
            "times": self.times,
            "observables": [ob["name"] for ob in self.observables],
            "values": preds.tolist(),
            "use_sampling": use_sampling, "coupling": coupling,
        }
