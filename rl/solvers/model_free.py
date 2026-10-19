"""
RL - Copyright © 2023 Iván Belenky @Leculette
"""

from collections.abc import Hashable
from typing import Literal

import numpy as np
from tqdm import tqdm

from rl.model_free import EpsilonSoftPolicy, ModelFree, ModelFreePolicy
from rl.types import SizedIterable
from rl.utils import (
    MAX_ITER,
    MAX_STEPS,
    Qpi,
    Sample,
    Samples,
    Transition,
    Vpi,
    VQPi,
    _check_ranges,
    _get_sample_step,
    _typecheck_all,
)


def get_sample[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    v: np.ndarray,
    q: np.ndarray,
    π: ModelFreePolicy,
    n_episode: int,
    optimize: bool,
) -> tuple[
    int,
    Vpi[StateT],
    Qpi[tuple[StateT, ActionT]],
    ModelFreePolicy | None,
]:
    _idx = n_episode
    _v, _q = (
        Vpi(v.copy(), MF.states),
        Qpi[tuple[StateT, ActionT]](q.copy(), MF.stateaction),
    )
    _pi = None
    if optimize:
        _pi = ModelFreePolicy(MF.actions.N, MF.states.N)
        _pi.pi = π.pi.copy()
    return (_idx, _v, _q, _pi)


def _set_s0_a0[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    s: StateT | None,
    a: ActionT | None,
) -> tuple[StateT, ActionT]:
    s_0, a_0 = MF.random_sa(value=True)
    s_0 = s_0 if s is None else s
    a_0 = a_0 if a is None else a
    return s_0, a_0


def _set_policy[StateT, ActionT](
    policy: ModelFreePolicy | None,
    eps: int | float | None,
    actions: SizedIterable[ActionT],
    states: SizedIterable[StateT],
) -> ModelFreePolicy:
    if not policy and eps:
        _typecheck_all(constants=[eps])
        _check_ranges(values=[eps], ranges=[(0, 1)])
        policy = EpsilonSoftPolicy(actions, states, eps=eps)
    elif not policy:
        policy = ModelFreePolicy(actions, states)

    return policy


def alpha_mc[StateT: Hashable, ActionT: Hashable](
    states: SizedIterable[StateT],
    actions: SizedIterable[ActionT],
    transition: Transition[StateT, ActionT],
    gamma: float = 0.9,
    alpha: float = 0.05,
    use_N: bool = False,
    first_visit: bool = True,
    exploring_starts: bool = True,
    n_episodes: int = MAX_ITER,
    max_steps: int = MAX_STEPS,
    samples: int = 1000,
    optimize: bool = False,
    policy: ModelFreePolicy | None = None,
    eps: float | None = None,
) -> tuple[
    VQPi[StateT, ActionT, ModelFreePolicy],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    """α-MC state and action-value function estimation, policy optimization

    Alpha weighted Monte Carlo state and action-value function estimation, policy
    optimization. By setting use_N to True, it will use the classical weighting
    schema, utilizing N(s) instead of a contstant α.

    Parameters
    ----------
    states : Sequence[Any]
    actions : Sequence[Any]
    transition : Callable[[Any,Any],[[Any,float], bool]]]
        transition must be a callable function that takes as arguments the
        (state, action) and returns (new_state, reward), end.
    gamma : float, optional
        Discount factor, by default 0.9
    alpha : float, optional
        Learning rate, by default 0.1
    use_N : bool, optional
        If true, it will use 1/N(s) (number of visits) instead of α
    first_visit : bool, optional
        If true, it will only use the first visit to a state, by default True
    exploring_starts : bool, optional
        Random action at the start of each episode.
    n_episodes : int, optional
        Number of episodes to simulate, by default 1E4
    max_steps : int, optional
        Maximum number of steps per episode, by default 1E3
    samples : int, optional
        Number of samples to take, by default 1000
    optimize : bool, optional
        Whether to optimize the policy or not, by default False
    policy : ModelFreePolicy, optional
        Policy to use, by default equal probability ModelFreePolicy
    eps : float, optional
        Epsilon for the EpsilonSoftPolicy, by default None (no exploration)

    Returns
    -------
    vqpi : tuple[VPi, QPi, Policy]
        Value function, action-value function, policy and samples if any.
    samples : tuple[int, Vpi, Qpi, Policy]
        Samples taken during the simulation if any. The first element is the
        index of the iteration, the second is the value function, the third is
        the action-value function and the fourth is the policy until
        optimization point idx.

    Raises
    ------
    TransitionException: transition calls function checks.
    """
    policy = _set_policy(policy, eps, actions, states)

    _typecheck_all(
        tabular_idxs=[states, actions],
        transition=transition,
        constants=[gamma, alpha, n_episodes, max_steps, samples],
        booleans=[use_N, first_visit, exploring_starts, optimize],
        policies=[policy],
    )

    _check_ranges(
        values=[gamma, alpha, n_episodes, max_steps, samples],
        ranges=[(0, 1), (0, 1), (1, np.inf), (1, np.inf), (1, 1001)],
    )

    sample_step = _get_sample_step(samples, n_episodes)

    model = ModelFree(states, actions, transition, gamma=gamma, policy=policy)
    v, q, final_samples = _visit_monte_carlo(
        model,
        first_visit,
        exploring_starts,
        use_N,
        alpha,
        int(n_episodes),
        max_steps,
        optimize,
        sample_step,
    )

    return VQPi(v, q, model.policy), final_samples


def _mc_step(v, q, t, s_t, a_t, s, a, n_s, n_sa, G, first_visit):
    if s_t not in s[: -(t + 1)] or not first_visit:
        n_s[s_t] = n_s[s_t] + 1
        v[s_t] = v[s_t] + (G - v[s_t]) / n_s[s_t]

    q_key = (s_t, a_t)
    if q_key not in zip(s[: -(t + 1)], a[: -(t + 1)]) or not first_visit:
        n_sa[q_key] = n_sa[q_key] + 1
        q[q_key] = q[q_key] + (G - q[q_key]) / n_sa[q_key]
        return True

    return False


def _mc_step_α(v, q, t, s_t, a_t, s, a, α, G, first_visit):
    if s_t not in s[: -(t + 1)] or not first_visit:
        v[s_t] = v[s_t] + α * (G - v[s_t])

    q_key = (s_t, a_t)
    if q_key not in zip(s[: -(t + 1)], a[: -(t + 1)]) or not first_visit:
        q[q_key] = q[q_key] + α * (G - q[q_key])
        return True

    return False


def _visit_monte_carlo[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    first_visit: bool,
    exploring_starts: bool,
    use_N: bool,
    alpha: float,
    n_episodes: int,
    max_steps: int,
    optimize: bool,
    sample_step: int,
) -> tuple[
    Vpi[StateT],
    Qpi[tuple[StateT, ActionT]],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    π = MF.policy
    γ = MF.gamma
    α = alpha

    samples: list[Sample[StateT, ActionT, ModelFreePolicy]] = []

    v, q = np.zeros(MF.states.N), np.zeros((MF.states.N, MF.actions.N))
    if use_N:
        n_s, n_sa = np.zeros(MF.states.N), np.zeros((MF.states.N, MF.actions.N))

    s_0, a_0 = MF.random_sa(value=True)

    for n_episode in tqdm(range(n_episodes), desc="Monte Carlo", unit="episodes"):
        if exploring_starts:
            s_0, a_0 = MF.random_sa(value=True)

        episode = MF.generate_episode(s_0, a_0, max_steps=max_steps)
        sar = np.array(episode)
        s, a, _ = sar.T

        G = 0
        for t, (s_t, a_t, r_tt) in enumerate(sar[::-1]):
            s_t, a_t = int(s_t), int(a_t)
            G = γ * G + r_tt
            if use_N:
                update = _mc_step(v, q, t, s_t, a_t, s, a, n_s, n_sa, G, first_visit)
            else:
                update = _mc_step_α(v, q, t, s_t, a_t, s, a, α, G, first_visit)
            if optimize and update:
                π.update_policy(q, s_t)

        if sample_step and n_episode % sample_step == 0:
            (idx, s_v, s_q, sample) = get_sample(MF, v, q, π, n_episode, optimize)
            samples.append(Sample(idx, s_v, s_q, sample))

    return (
        Vpi(v, MF.states),
        Qpi[tuple[StateT, ActionT]](q, MF.stateaction),
        Samples(samples),
    )


def off_policy_mc[StateT: Hashable, ActionT: Hashable](
    states: SizedIterable[StateT],
    actions: SizedIterable[ActionT],
    transition: Transition[StateT, ActionT],
    gamma: float = 0.9,
    first_visit: bool = True,
    ordinary: bool = False,
    n_episodes: int = MAX_ITER,
    max_steps: int = MAX_STEPS,
    samples: int = 1000,
    optimize: bool = False,
    policy: ModelFreePolicy | None = None,
    eps: float | None = None,
    b: ModelFreePolicy | None = None,
) -> tuple[
    VQPi[StateT, ActionT, ModelFreePolicy],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    """Off-policy Monte Carlo state and action value function estimation, policy

    Off policy Monte Carlo method for estimating state and action-value functtions
    as well as optimizing policies. If no behavior policy is provided an
    equal probability one for each (s,a) pair will be used. In order to guarantee
    convergence you must specify

    Parameters
    ----------
    states : Sequence[Any]
    actions : Sequence[Any]
    transition : Callable[[Any,Any],[[Any,float], bool]]]
        transition must be a callable function that takes as arguments the
        (state, action) and returns (new_state, reward), end.
    gamma : float, optional
        Discount factor, by default 0.9
    first_visit : bool, optional
        If true, it will only use the first visit to a state, by default True
    ordinary : bool, optional
        ordinary sampling, beware! high variance, by default False
    n_episodes : int, optional
        Number of episodes to simulate, by default 1E4
    max_steps : int, optional
        Maximum number of steps per episode, by default 1E3
    samples : int, optional
        Number of samples to take, by default 1000
    optimize : bool, optional
        Whether to optimize the policy or not, by default False
    policy : ModelFreePolicy, optional
        Policy to use, by default equal probability ModelFreePolicy
    eps : float, optional
        Epsilon for the EpsilonSoftPolicy, by default None (no exploration)
    b : ModelFreePolicy, optional
        Behavior policy, by default None (equal probability ModelFreePolicy)

    Returns
    -------
    vqpi : tuple[VPi, QPi, Policy]
        Value function, action-value function, policy and samples if any.
    samples : tuple[int, List[Vpi], List[Qpi], List[np.ndarray]]
        Samples taken during the simulation if any. The first element is the
        index of the iteration, the second is the value function, the third is
        the action-value function and the fourth is the TODO:.

    Raises
    ------
    TransitionException: transition calls function checks.
    """

    policy = _set_policy(policy, eps, actions, states)
    if not b:
        b = ModelFreePolicy(actions, states)

    _typecheck_all(
        tabular_idxs=[states, actions],
        transition=transition,
        constants=[gamma, n_episodes, max_steps, samples],
        booleans=[first_visit, optimize],
        policies=[policy, b],
    )
    _check_ranges(
        values=[gamma, n_episodes, max_steps, samples],
        ranges=[(0, 1), (1, np.inf), (1, np.inf), (1, 1001)],
    )

    sample_step = _get_sample_step(samples, n_episodes)

    model = ModelFree(states, actions, transition, gamma=gamma, policy=policy)
    v, q, final_samples = _off_policy_monte_carlo(
        model,
        b,
        int(n_episodes),
        max_steps,
        first_visit,
        ordinary,
        optimize,
        sample_step,
    )

    return VQPi(v, q, policy), final_samples


def _mc_step_off(q, v, t, s_t, a_t, s, a, G, w, c, c_q, first_visit, ordinary):
    c_add = 1 if ordinary else w
    denom = w if ordinary else 1

    if s_t not in s[: -(t + 1)] or not first_visit:
        c[s_t] = c[s_t] + c_add
        if w < 1e-10:
            if ordinary:
                v[s_t] = v[s_t] - 1 / c[s_t] * v[s_t]
        else:
            v[s_t] = v[s_t] + w / c[s_t] * (G - v[s_t] / denom)

    q_key = (s_t, a_t)
    if q_key not in zip(s[: -(t + 1)], a[: -(t + 1)]) or not first_visit:
        c_q[q_key] = c_q[q_key] + c_add
        if w < 1e-10:
            if ordinary:
                q[q_key] = q[q_key] - 1 / c_q[q_key] * q[q_key]
        else:
            q[q_key] = q[q_key] + w / c_q[q_key] * (G - q[q_key] / denom)
        return True

    return False


def _off_policy_monte_carlo[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    off_policy: ModelFreePolicy,
    n_episodes: int,
    max_steps: int,
    first_visit: bool,
    ordinary: bool,
    optimize: bool,
    sample_step: int,
) -> tuple[
    Vpi[StateT],
    Qpi[tuple[StateT, ActionT]],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    γ = MF.gamma
    b = off_policy
    π = MF.policy

    samples = Samples[StateT, ActionT, ModelFreePolicy]()

    v, q = np.zeros(MF.states.N), np.zeros((MF.states.N, MF.actions.N))
    c, c_q = np.zeros(MF.states.N), np.zeros((MF.states.N, MF.actions.N))

    for n_episode in tqdm(
        range(int(n_episodes)), desc="Off-policy MC", unit="episodes"
    ):
        G = 0.0
        s_0, a_0 = MF.random_sa(value=True)
        episode = MF.generate_episode(s_0, a_0, b, max_steps)
        sar = np.array(episode)
        s, a, _ = sar.T

        w = 1.0
        for t, (s_t, a_t, r_tt) in enumerate(sar[::-1]):
            if w < 1e-10:
                break

            s_t, a_t = int(s_t), int(a_t)

            rho = π.pi_as(a_t, s_t) / b.pi_as(a_t, s_t)
            w = w * rho

            G = γ * G + r_tt
            update = _mc_step_off(
                q, v, t, s_t, a_t, s, a, G, w, c, c_q, first_visit, ordinary
            )

            if update and optimize:
                π.update_policy(q, s_t)

        if sample_step and n_episode % sample_step == 0:
            (idx, s_v, s_q, sample) = get_sample(MF, v, q, π, n_episode, optimize)
            samples.append(Sample(idx, s_v, s_q, sample))

    return (
        Vpi(v, MF.states),
        Qpi[tuple[StateT, ActionT]](q, MF.stateaction),
        Samples(samples),
    )


def tdn[StateT: Hashable, ActionT: Hashable](
    states: SizedIterable[StateT],
    actions: SizedIterable[ActionT],
    transition: Transition[StateT, ActionT],
    state_0: StateT | None = None,
    action_0: ActionT | None = None,
    gamma: float = 0.9,
    n: int = 1,
    alpha: float = 0.05,
    n_episodes: int = MAX_ITER,
    policy: ModelFreePolicy | None = None,
    eps: float | None = None,
    optimize: bool = False,
    method: str = "sarsa",
    samples: int = 1000,
    max_steps: int = MAX_STEPS,
) -> tuple[
    VQPi[StateT, ActionT, ModelFreePolicy],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    """N-temporal differences algorithm.

    Temporal differences algorithm for estimating the value function of a
    policy, improve it and analyze it.

    Parameters
    ----------
    states : Sequence[Any]
    actions : Sequence[Any]
    transition : Callable[[Any,Any],[[Any,float], bool]]]
        transition must be a callable function that takes as arguments the
        (state, action) and returns (new_state, reward), end.
    state_0 : Any, optional
        Initial state, by default None (random)
    action_0 : Any, optional
        Initial action, by default None (random)
    gamma : float, optional
        Discount factor, by default 0.9
    n : int, optional
        Number of steps to look ahead, by default 1
    alpha : float, optional
        Learning rate, by default 0.1
    n_episodes : int, optional
        Number of episodes to simulate, by default 1E4
    max_steps : int, optional
        Maximum number of steps per episode, by default 1E3
    policy : ModelFreePolicy, optional
        Policy to use, by default equal probability ModelFreePolicy
    eps : float, optional
        Epsilon value for the epsilon-soft policy, by default None (no exploration)
    optimize : bool, optional
        Whether to optimize the policy or not, by default False
    samples : int, optional
        Number of samples to take, by default 1000

    Returns
    -------
    vqpi : tuple[VPi, QPi, Policy]
        Value function, action-value function, policy and samples if any.
    samples : tuple[int, List[Vpi], List[Qpi], List[np.ndarray]]
        Samples taken during the simulation if any. The first element is the
        index of the iteration, the second is the value function, the third is
        the action-value function and the fourth is the TODO:.

    Raises
    ------
    TypeError: If any of the arguments is not of the correct type.

    Examples
    --------
    Define state action pairs
    >>> from rl import tdn
    >>> states = [0]
    >>> actions = ['left', 'right']
    Define the transition method, taking (state, action)
    and returning (new_state, reward), end
    >>> def state_transition(state, action):
    >>>   if action == 'right':
    >>>     return (state, 0), True
    >>>   if action == 'left':
    >>>     threshold = np.random.random()
    >>>   if threshold > 0.9:
    >>>     return (state, 1), True
    >>>   else:
    >>>     return (state, 0), False
    Solve!
    >>> tdn(states, actions, state_transition, gamma=1, n=3, alpha=0.05)
    (array([0.134]), array([[0.513., 0.]]), <class 'ModelFreePolicy'>, None)
    """
    policy = _set_policy(policy, eps, actions, states)

    if method not in METHODS:
        raise ValueError(
            f"Unknown method {method}\n"
            "Available methods are (sarsa, sarsa_on, qlearning, expected_sarsa"
            ", dqlearning)"
        )

    _typecheck_all(
        tabular_idxs=[states, actions],
        transition=transition,
        constants=[gamma, n, alpha, n_episodes, samples, max_steps],
        booleans=[optimize],
        policies=[policy],
    )

    sample_step = _get_sample_step(samples, n_episodes)

    model = ModelFree(states, actions, transition, gamma=gamma, policy=policy)

    _tdn = METHOD_MAP[method]

    v, q, samples = _tdn(
        model,
        state_0,
        action_0,
        n,
        alpha,
        int(n_episodes),
        max_steps,
        optimize,
        method,  # type: ignore
        sample_step,
    )

    return VQPi(v, q, policy), samples


def _td_step(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    t: int,
    T: int,
    n: int,
    v: np.ndarray,
    q: np.ndarray,
    γ: float,
    α: float,
    gammatron: np.ndarray,
    _: ModelFreePolicy | None = None,
):
    """td step update"""
    s_t, a_t, rr = s[t], a[t], r[t : t + n]
    G = np.dot(gammatron[: rr.shape[0]], rr)
    G_v, G_q = G, G
    if t + n < T:
        G_v = G_v + (γ**n) * v[s[t + n]]
        G_q = G_q + (γ**n) * q[s[t + n], a[t + n]]

    v[s_t] = v[s_t] + α * (G_v - v[s_t])
    q_key = (s_t, a_t)
    q[q_key] = q[q_key] + α * (G_q - q[q_key])


def _td_qlearning(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    t: int,
    T: int,
    n: int,
    v: np.ndarray,
    q: np.ndarray,
    γ: float,
    α: float,
    gammatron: np.ndarray,
    π: ModelFreePolicy | None = None,
):
    """td qlearning update"""
    s_t, a_t, rr = s[t], a[t], r[t : t + n]
    G = np.dot(gammatron[: rr.shape[0]], rr)
    if t + n < T:
        G = G + (γ**n) * np.max(q[s[t + n]])

    v[s_t] = v[s_t] + α * (G - v[s_t])
    q_key = (s_t, a_t)
    q[q_key] = q[q_key] + α * (G - q[q_key])


def _td_expected_sarsa(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    t: int,
    T: int,
    n: int,
    v: np.ndarray,
    q: np.ndarray,
    γ: float,
    α: float,
    gammatron: np.ndarray,
    π: ModelFreePolicy,
):
    s_t, a_t, rr = s[t], a[t], r[t : t + n]
    G = np.dot(gammatron[: rr.shape[0]], rr)
    if t + n < T:
        G = G + (γ**n) * np.dot(π.pi[s[t + n]], q[s[t + n]])

    v[s_t] = v[s_t] + α * (G - v[s_t])
    q_key = (s_t, a_t)
    q[q_key] = q[q_key] + α * (G - q[q_key])


STEP_MAP = {
    "sarsa": _td_step,
    "qlearning": _td_qlearning,
    "expected_sarsa": _td_expected_sarsa,
}


def _tdn_onoff[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    s_0: StateT | None,
    a_0: ActionT | None,
    n: int,
    alpha: float,
    n_episodes: int,
    max_steps: int,
    optimize: bool,
    method: Literal["sarsa_on", "sarsa", "qlearning", "expected_sarsa", "dqlearning"],
    sample_step: int,
):
    """N-temporal differences algorithm.

    This is the basic implementation of the N-temporal difference algorithm.
    When optimizing the policy, the method for updating will be quasi-off
    policy. That is the updates are taking place with respect to the q-values
    updated on each step, but each step corresponds to the old policy. This
    implies that at the beginning of the updates are strictly on policy, and
    at the end, when probably all the states have been visited, the updates
    are off policy.
    """
    π = MF.policy
    α = alpha
    γ = MF.gamma
    gammatron = np.array([γ**i for i in range(n)])
    v, q = MF.init_vq()

    f_step = STEP_MAP[method]

    samples = []
    for n_episode in tqdm(range(n_episodes), desc=f"td({n - 1})", unit="episode"):
        if not s_0:
            s_0, _ = MF.random_sa(value=True)
        if not a_0:
            _, a_0 = MF.random_sa(value=True)
        episode = MF.generate_episode(s_0, a_0, π, max_steps)

        sar = np.array(episode)
        s, a, r = sar[:, 0], sar[:, 1], sar[:, 2]

        s = s.astype(int)
        a = a.astype(int)

        T = s.shape[0]
        for t in range(T):
            f_step(s, a, r, t, T, n, v, q, γ, α, gammatron, π)
            # episode is already set so next step is not generated
            # via a greedy strategy, each episode generation is greedy
            if optimize:
                # in/out-place update for current and next episode
                # off policy without importance weighting
                π.update_policy(q, s[t])

        if sample_step and n_episode % sample_step == 0:
            samples.append(get_sample(MF, v, q, π, n_episode, optimize))

    return v, q, samples


def _td_dq_step(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    t: int,
    T: int,
    n: int,
    v1: np.ndarray,
    q1: np.ndarray,
    v2: np.ndarray,
    q2: np.ndarray,
    γ: float,
    α: float,
    gammatron: np.ndarray,
    π: ModelFreePolicy,
):
    """td step update"""
    s_t, a_t, rr = s[t], a[t], r[t : t + n]
    G = np.dot(gammatron[: rr.shape[0]], rr)
    G_v, G_q = G, G
    if t + n < T:
        G_v = G_v + (γ**n) * v2[s[t + n]]
        G_q = G_q + (γ**n) * q2[s[t + n], np.argmax(q1[s[t + n]])]

    v1[s_t] = v1[s_t] + α * (G_v - v1[s_t])
    q_key = (s_t, a_t)
    q1[q_key] = q1[q_key] + α * (G_q - q1[q_key])


def _double_q[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    s_0: StateT | None,
    a_0: ActionT | None,
    n: int,
    alpha: float,
    n_episodes: int,
    max_steps: int,
    optimize: bool,
    method: Literal["sarsa_on", "sarsa", "qlearning", "expected_sarsa", "dqlearning"],
    sample_step: int,
):
    π, α, γ = MF.policy, alpha, MF.gamma
    gammatron = np.array([γ**i for i in range(n)])

    v1, q1 = MF.init_vq()
    v2, q2 = MF.init_vq()
    v, q = MF.init_vq()

    samples = []
    for n_episode in tqdm(range(n_episodes)):
        s_0, a_0 = _set_s0_a0(MF, s_0, a_0)
        episode = MF.generate_episode(s_0, a_0, π, max_steps)

        sar = np.array(episode)
        s, a, r = sar[:, 0], sar[:, 1], sar[:, 2]

        s = s.astype(int)
        a = a.astype(int)

        T = s.shape[0]
        for t in range(T):
            if np.random.rand() < 0.5:
                _td_dq_step(s, a, r, t, T, n, v1, q1, v2, q2, γ, α, gammatron, π)
            else:
                _td_dq_step(s, a, r, t, T, n, v2, q2, v1, q1, γ, α, gammatron, π)

            v = (v1 + v2) / 2
            q = (q1 + q2) / 2

            if optimize:
                π.update_policy(q, s[t])

        if sample_step and n_episode % sample_step == 0:
            samples.append(get_sample(MF, v, q, π, n_episode, optimize))

    return v, q, samples


def _tdn_on[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    s_0: StateT | None,
    a_0: ActionT | None,
    n: int,
    alpha: float,
    n_episodes: int,
    max_steps: int,
    optimize: bool,
    method: Literal["sarsa_on", "sarsa", "qlearning", "expected_sarsa", "dqlearning"],
    sample_step: int,
):
    """N-temporal differences algorithm for learning.

    Super slow and inefficient, but readable and replicated exactly
    from sutton's n-step SARSA
    """
    π, α, γ = MF.policy, alpha, MF.gamma
    gammatron = np.array([γ**i for i in range(n)])

    v, q = MF.init_vq()

    samples = []
    for n_episode in tqdm(
        range(n_episodes), desc=f"td({n - 1}) variant", unit="episode"
    ):
        s_0, a_0 = _set_s0_a0(MF, s_0, a_0)

        s = MF.states.get_index(s_0)
        a = MF.actions.get_index(a_0)
        T = int(max_steps)
        R, A, S, G = [], [a], [s], 0
        for t in range(T):
            if t < T:
                (s, r), end = MF.step_transition(s, a)
                R.append(r)
                S.append(s)
                if end:
                    T = t + 1
                else:
                    a = π(s)
                    A.append(a)

            tau = t - n + 1
            if tau >= 0:
                rr = np.array(R[tau : min(tau + n, T)])
                G = gammatron[: rr.shape[0]].dot(rr)
                G_v, G_q = G, G
                if tau + n < T:
                    G_v = G_v + γ**n * v[S[tau + n]]
                    G_q = G_q + γ**n * q[S[tau + n], A[tau + n]]

                s_t = S[tau]
                a_t = A[tau]
                v[s_t] = v[s_t] + α * (G_v - v[s_t])
                q[(s_t, a_t)] = q[(s_t, a_t)] + α * (G_q - q[(s_t, a_t)])

                π.update_policy(q, s_t)

            if tau == T - 1:
                break

        if n_episode % sample_step == 0:
            samples.append(get_sample(MF, v, q, π, n_episode, optimize))

    return v, q, samples


METHOD_MAP = {
    "sarsa_on": _tdn_on,
    "sarsa": _tdn_onoff,
    "qlearning": _tdn_onoff,
    "expected_sarsa": _tdn_onoff,
    "dqlearning": _double_q,
}


METHODS = METHOD_MAP.keys()


def n_tree_backup[StateT: Hashable, ActionT: Hashable](
    states: SizedIterable[StateT],
    actions: SizedIterable[ActionT],
    transition: Transition[StateT, ActionT],
    state_0: StateT | None = None,
    action_0: ActionT | None = None,
    gamma: float = 1.0,
    n: int = 1,
    alpha: float = 0.05,
    n_episodes: int = MAX_ITER,
    policy: ModelFreePolicy | None = None,
    eps: float | None = None,
    optimize: bool = False,
    samples: int = 1000,
    max_steps: int = MAX_STEPS,
) -> tuple[
    VQPi[StateT, ActionT, ModelFreePolicy],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    """N-temporal differences algorithm.

    Temporal differences algorithm for estimating the value function of a
    policy, improve it and analyze it.

    Parameters
    ----------
    states : Sequence[Any]
    actions : Sequence[Any]
    state_0 : Any, optional
        Initial state, by default None (random)
    action_0 : Any, optional
        Initial action, by default None (random)
    transition : Callable[[Any,Any],[[Any,float], bool]]]
        transition must be a callable function that takes as arguments the
        (state, action) and returns (new_state, reward), end.
    gamma : float, optional
        Discount factor, by default 0.9
    n : int, optional
        Number of steps to look ahead, by default 1
    alpha : float, optional
        Learning rate, by default 0.1
    n_episodes : int, optional
        Number of episodes to simulate, by default 1E4
    max_steps : int, optional
        Maximum number of steps per episode, by default 1E3
    policy : ModelFreePolicy, optional
        Policy to use, by default equal probability ModelFreePolicy
    eps : float, optional
        Epsilon value for the epsilon-soft policy, by default None (no exploration)
    optimize : bool, optional
        Whether to optimize the policy or not, by default False
    samples : int, optional
        Number of samples to take, by default 1000

    Returns
    -------
    vqpi : tuple[VPi, QPi, Policy]
        Value function, action-value function, policy and samples if any.
    samples : tuple[int, List[Vpi], List[Qpi], List[ModelFreePolicy]]
        Samples taken during the simulation if any. The first element is the
        index of the iteration, the second is the value function, the third is
        the action-value function and the fourth is the TODO:.

    Raises
    ------
    TransitionException: Ill defined transitions.
    """
    policy = _set_policy(policy, eps, actions, states)

    _typecheck_all(
        tabular_idxs=[states, actions],
        transition=transition,
        constants=[gamma, n, alpha, n_episodes, samples, max_steps],
        booleans=[optimize],
        policies=[policy],
    )

    sample_step = _get_sample_step(samples, n_episodes)

    model = ModelFree(states, actions, transition, gamma=gamma, policy=policy)

    v, q, final_samples = _n_tree_backup(
        model,
        state_0,
        action_0,
        n,
        alpha,
        int(n_episodes),
        max_steps,
        optimize,
        sample_step,
    )

    return VQPi(v, q, policy), final_samples


def _n_tree_backup[StateT: Hashable, ActionT: Hashable](
    MF: ModelFree[StateT, ActionT],
    s_0: StateT | None,
    a_0: ActionT | None,
    n: int,
    alpha: float,
    n_episodes: int,
    max_steps: int,
    optimize: bool,
    sample_step: int,
) -> tuple[
    Vpi[StateT],
    Qpi[tuple[StateT, ActionT]],
    Samples[StateT, ActionT, ModelFreePolicy],
]:
    π, α, γ = MF.policy, alpha, MF.gamma

    v, q = MF.init_vq()

    samples = []

    for n_episode in tqdm(range(n_episodes), desc=f"{n}-Tree Backup", unit="episodes"):
        s_0, a_0 = _set_s0_a0(MF, s_0, a_0)

        s = MF.states.get_index(s_0)
        a = MF.actions.get_index(a_0)
        T = int(max_steps)
        R, A, S, G = [], [a], [s], 0

        for t in range(T):
            if t < T:
                (s, r), end = MF.step_transition(s, a)
                R.append(r)
                S.append(s)
                if end:
                    T = t + 1
                else:
                    _, a = MF.random_sa()
                    A.append(a)

            tau = t - n + 1
            if tau >= 0:
                if t + 1 >= T:
                    G = R[-1]
                else:
                    G = R[t] + γ * np.dot(π.pi[S[t]], q[S[t]])

                for k in range(min(t, T - 1), tau):
                    G = (
                        R[k - 1]
                        + γ * np.dot(π.pi[S[k - 1]], q[S[k - 1]])
                        + γ * π.pi[S[k - 1], A[k - 1]] * (G - q[S[k - 1], A[k - 1]])
                    )

                q[S[tau], A[tau]] += α * (G - q[S[tau], A[tau]])

                if optimize:
                    π.update_policy(q, S[tau])

            if tau == T - 1:
                break

        if n_episode % sample_step == 0:
            sample = get_sample(MF, v, q, π, n_episode, optimize)
            samples.append(Sample(*sample))

    return (
        Vpi(v, MF.states),
        Qpi[tuple[StateT, ActionT]](q, MF.stateaction),
        Samples(samples),
    )
