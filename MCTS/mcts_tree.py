import math
import random
from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Any

from filters import GraphNode, KGENode, LLMNode
from node import SearchNode
from setup_logger import setup_logger, rank_logger


def _node_action_name(node_or_cls) -> Optional[str]:
    cls = node_or_cls if isinstance(node_or_cls, type) else node_or_cls.__class__
    name = cls.__name__
    if name == "GraphNode":
        return "Graph"
    if name == "KGENode":
        return "KGE"
    if name == "LLMNode":
        return "LLM"
    return None


class MCTS:
    """Monte Carlo Tree Search实现"""

    def __init__(
        self,
        rank: int,
        exploration_weight: float = 1.0,
        rollout_policy=None,
        adaptive_exploration: bool = False,
    ):
        """
        初始化MCTS

        Args:
            exploration_weight: UCT公式中的探索权重基础参数 c_0
            rollout_policy: Rollout在线学习策略
            adaptive_exploration: 是否启用预算退火探索率 c_t = c_0 * sqrt(max(0.1, 1 - b_t / N_max))
        """
        self.exploration_weight = exploration_weight
        self.rollout_policy = rollout_policy
        self.adaptive_exploration = adaptive_exploration
        self.logger = setup_logger(self.__class__.__name__)
        self.rank = rank
        self.reset()

    def reset(self):
        """重置MCTS状态"""
        self.Q = defaultdict(float)  # 节点累计奖励
        self.N = defaultdict(int)    # 节点访问次数
        self.explored = set()        # 已探索节点集合
        self.current_budget_used = 0
        self.total_budget = 1
        self.last_action_counts: Dict[str, int] = {"Graph": 0, "KGE": 0, "LLM": 0}
        self._rollout_path_taken = None

    def _get_effective_exploration_weight(self) -> float:
        """计算当前探索权重（支持预算退火）"""
        if not self.adaptive_exploration:
            return self.exploration_weight
        ratio = self.current_budget_used / max(1, self.total_budget)
        return self.exploration_weight * math.sqrt(max(0.1, 1.0 - ratio))

    def do_iteration(
        self,
        root_node: SearchNode,
        budget_used: int = 0,
        total_budget: Optional[int] = None,
    ) -> Tuple[List[Tuple[str, str, str]], int]:
        """
        执行一次完整的MCTS迭代

        Args:
            root_node: 搜索根节点
            budget_used: 当前已消耗预算（用于退火探索率）
            total_budget: 当前搜索总预算（用于退火探索率）

        Returns:
            (发现的正确三元组列表, 使用的分类器调用次数)
        """
        self.current_budget_used = budget_used
        if total_budget is not None and total_budget > 0:
            self.total_budget = total_budget

        rank_logger(self.logger, self.rank)("Starting MCTS iteration")

        # Step 1: Selection - 选择到叶子节点的路径
        path = self._select(root_node)
        leaf = path[-1]

        rank_logger(self.logger, self.rank)(
            f"Selected path length: {len(path)}, leaf type: {leaf.__class__.__name__}")

        # Step 2: Expansion - 扩展叶子节点（如果不是终端节点）
        self._expand(leaf)

        # Step 3: Rollout - 在叶子节点或新扩展的节点上进行评估
        rollout_results, total_budget_used = self._rollout(leaf)

        # 统计本次迭代中树选择与 rollout 使用的过滤动作频次
        action_counts = {"Graph": 0, "KGE": 0, "LLM": 0}
        for node in path[1:]:
            aname = _node_action_name(node)
            if aname:
                action_counts[aname] += 1
        if self._rollout_path_taken:
            for _, action_cls in self._rollout_path_taken:
                aname = _node_action_name(action_cls)
                if aname:
                    action_counts[aname] += 1
        self.last_action_counts = action_counts

        # Step 4: Backpropagation
        reward = self._calculate_reward(rollout_results, total_budget_used)
        self._backpropagate(path, reward)

        # Step 5: Update the policy
        if self.rollout_policy and self._rollout_path_taken is not None:
            self.rollout_policy.update(self._rollout_path_taken, reward)

        return rollout_results, total_budget_used
    def _select(self, node: SearchNode) -> List[SearchNode]:
        """
        Selection阶段：从根节点开始，使用UCT策略选择到叶子节点的路径

        Args:
            node: 当前节点

        Returns:
            从根节点到叶子节点的路径
        """
        path = []

        while True:
            path.append(node)

            if node not in self.explored or node.is_terminal():
                # 找到未探索的节点或终端节点
                return path

            # 检查是否有未探索的子节点
            children = node.find_children()
            unexplored = children - self.explored

            if unexplored:
                child = min(unexplored, key=lambda c: type(c).__name__)
                path.append(child)
                return path

            # 所有子节点都已探索，使用UCT选择最优子节点
            node = self._uct_select(node)

    def _uct_select(self, node: SearchNode) -> SearchNode:
        """
        使用UCT公式选择最优子节点

        Args:
            node: 父节点

        Returns:
            选中的子节点
        """
        children = node.find_children()

        # 确保所有子节点都被探索过
        assert all(child in self.explored for child in children), \
            "UCT selection called with unexplored children"

        # 使用UCT公式选择
        return max(children, key=self._get_uct_value)

    def _get_uct_value(self, node: SearchNode) -> float:
        """
        计算节点的UCT值

        Args:
            node: 节点

        Returns:
            UCT值
        """
        if self.N[node] == 0:
            return float('inf')  # 未访问的节点具有最高优先级

        exploitation = self.Q[node] / self.N[node]  # 开发项
        parent_visits = max(1, self.N[node.parent]) if node.parent is not None else 1
        eff_c = self._get_effective_exploration_weight()
        exploration = eff_c * math.sqrt(
            math.log(parent_visits) / self.N[node]
        )  # 探索项

        return exploitation + exploration
    def _expand(self, node: SearchNode):
        if node in self.explored:
            return
        if not node.is_terminal():
            node.expand()
        self.explored.add(node)

    def _rollout(self, node: SearchNode) -> Tuple[List[Tuple[str, str, str]], int]:
        """
        Rollout阶段：使用在线学习策略（或随机策略）来评估节点质量

        Returns:
            (发现的正确三元组列表, 使用的分类器调用次数)
        """
        current_node = node
        rollout_path = []  # 记录(状态节点, 所选动作类)的决策路径

        while not current_node.is_terminal():
            child_context = current_node._make_child_context()

            # 确定当前所有可能的动作
            potential_actions = [GraphNode, KGENode, LLMNode]

            # 如果配置了学习策略，则使用它来选择动作
            if self.rollout_policy:
                chosen_action_class = self.rollout_policy.get_action(current_node, potential_actions)
            # 否则，退回至纯随机选择
            else:
                chosen_action_class = random.choice(potential_actions)

            # 记录下这次的决策
            rollout_path.append((current_node, chosen_action_class))

            # 执行选择的动作，进入下一个状态
            current_node = chosen_action_class(child_context)

        # 到达终端节点，进行最终评估
        results, budget_used = current_node.evaluate_candidates()

        # 保存 rollout 路径供外部使用
        self._rollout_path_taken = rollout_path

        return results, budget_used

    def _calculate_reward(self, rollout_results: List[Tuple[str, str, str]], total_budget_used: int) -> float:
        """
        根据rollout结果计算奖励值

        Args:
            rollout_results: rollout阶段发现的正确三元组列表

        Returns:
            奖励值
        """
        reward = len(rollout_results) / (total_budget_used + 1)  # 避免除以零

        rank_logger(self.logger, self.rank)(
            f"Calculated reward: {reward} from {len(rollout_results)} correct triplets")

        return reward

    def _backpropagate(self, path: List[SearchNode], reward: float):
        """
        Backpropagation阶段：沿路径向上传播奖励

        Args:
            path: 从根到叶子的节点路径
            reward: 奖励值
        """
        rank_logger(self.logger, self.rank)(
            f"Backpropagating reward {reward} along path of length {len(path)}")

        for node in reversed(path):
            self.N[node] += 1
            self.Q[node] += reward


    def export_tree_trace(self, root_node: SearchNode, max_depth: int = 6) -> Dict[str, Any]:
        """导出已探索的 MCTS 搜索树快照，用于可视化与过程分析"""
        def _serialize(node: SearchNode, depth: int) -> Dict[str, Any]:
            visits = int(self.N.get(node, 0))
            total_q = float(self.Q.get(node, 0.0))
            avg_q = (total_q / visits) if visits > 0 else 0.0
            if node.parent is not None and visits > 0:
                uct = self._get_uct_value(node)
                uct_val = round(float(uct), 6) if math.isfinite(uct) else None
            else:
                uct_val = None

            entry: Dict[str, Any] = {
                "node_type": node.__class__.__name__,
                "action": _node_action_name(node) or "Root",
                "depth": depth,
                "num_candidates": len(node.candidate_entities),
                "is_terminal": bool(node.is_terminal()),
                "visits": visits,
                "total_reward": round(total_q, 6),
                "avg_reward": round(avg_q, 6),
                "uct_value": uct_val,
                "children": [],
            }
            if depth < max_depth and node.children:
                ordered_children = sorted(
                    node.children,
                    key=lambda c: c.__class__.__name__,
                )
                for child in ordered_children:
                    if child in self.explored or self.N.get(child, 0) > 0:
                        entry["children"].append(_serialize(child, depth + 1))
            return entry

        return _serialize(root_node, 0)
