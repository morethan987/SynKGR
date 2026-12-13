"""Visit-decayed contextual rollout policy for MCTS (implements paper Eq. 4)."""

from collections import defaultdict
import math
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from node import SearchNode


class MomentumRewardPolicy:
    """Contextual bandit rollout policy with 1/N visit-decayed exploitation.

    Score(a_i) = Q_bar_i / N(a_i) + c' * sqrt(ln(sum_j N(a_j)) / N(a_i))
    where Q_bar_i is the running mean reward in the discrete candidate-size bucket.
    Dividing Q_bar_i by N(a_i) intentionally decays marginal exploitation so the
    search rotates across complementary filters before any leaf subspace depletes.
    """

    def __init__(self, rank: int = 0, exploration_factor: float = 1.414):
        del rank
        self.exploration_factor = exploration_factor

        self.q_values: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.state_total_counts: dict[str, int] = defaultdict(int)

    @staticmethod
    def _get_state_key(node: "SearchNode") -> str:
        n = len(node.candidate_entities)
        if n > 1000:
            return "size:large"
        if n > 100:
            return "size:medium"
        return "size:small"

    def get_action(self, node: "SearchNode", potential_actions: list[type]) -> type:
        state_key = self._get_state_key(node)
        total_visits = self.state_total_counts[state_key]
        if total_visits == 0:
            return random.choice(potential_actions)

        best_action = potential_actions[0]
        max_score = float("-inf")
        for action_cls in potential_actions:
            akey = action_cls.__name__
            n = self.counts[state_key][akey]
            if n == 0:
                return action_cls
            # Intentional 1/N decay on mean reward Q_bar (paper Eq. 4)
            exploit = self.q_values[state_key][akey] / n
            explore = self.exploration_factor * math.sqrt(math.log(total_visits) / n)
            score = exploit + explore
            if score > max_score:
                max_score = score
                best_action = action_cls
        return best_action

    def update(self, rollout_path: list[tuple["SearchNode", type]], reward: float) -> None:
        for state_node, action_cls in rollout_path:
            skey = self._get_state_key(state_node)
            akey = action_cls.__name__
            self.counts[skey][akey] += 1
            self.state_total_counts[skey] += 1
            n = self.counts[skey][akey]
            q_old = self.q_values[skey][akey]
            self.q_values[skey][akey] = q_old + (reward - q_old) / n


