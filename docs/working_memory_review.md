# `WorkingMemory` 代码检查问题记录

检查目标：`hello_agents/memory/types/working.py`

## 1. 必现错误（阻断运行）

| 编号 | 位置 | 问题描述 | 修复方案 |
| --- | --- | --- | --- |
| E1 | 类定义 | 缺少 `BaseMemory` 抽象方法 `has_memory()`、`clear()`、`get_stats()`，无法实例化 | 补齐这三个抽象方法，并顺便提供 `get_all()` 供 `MemoryManager.consolidate_memories()` 使用 |
| E2 | 第 64/73/86/88/102/115 行 | 属性名混用：`__init__` 和 `add` 用 `self.memories`，其余方法误写成 `self.memory_store` | 全部统一为 `self.memories` |
| E3 | `add()` 第 37–54 行 | 签名声明返回 `-> str`，但缺少 `return` 语句（实际返回 `None`） | 末尾补上 `return memory_item.id`（空 ID 时调用 `self._generate_id()` 兜底） |
| E4 | `update()` / token 计数 | `update()` 更新 `content` 或 `importance` 后未同步 `current_token_count` 与淘汰队列；且 `len(content.split())` 对中文无效 | 新增 `_estimate_tokens()` 处理中文/混合文本，在 `update()` 中按差值更新 `current_token_count` |

## 2. 逻辑隐患

| 编号 | 位置 | 问题描述 | 修复方案 |
| --- | --- | --- | --- |
| L1 | `_calculate_importance()` 第 106 行 | 覆盖了基类 `BaseMemory._calculate_importance(content, base_importance=0.5)` 的签名；且计算结果未写回 `memory_item.importance`，忽略了调用方传入的高重要性分数 | 移除对基类方法的覆盖，改用独立的 `_eviction_score(item, now)`，基于 `item.importance` 与时间衰减计算淘汰优先级 |
| L2 | `_check_capacity()` 第 115–120 行 | 维护 `self.memories` 与 `self.memory_priority_queue` 两份列表易不同步，且 `while` 条件未保护队列为空，存在死循环风险；单条超限记忆也会在添加后被立即删掉 | 工作记忆容量通常很小（10–20 条），移除冗余的 `memory_priority_queue`，直接对 `self.memories` 计算最小值淘汰，并加 `len(self.memories) > 1` 保护 |
| L3 | `retrieve()` 第 56–68 行 | 未支持 `kwargs` 中的 `min_importance`、`user_id` 过滤 | 从 `kwargs` 读取并过滤；空查询字符串时返回按重要性和时间排序的记忆 |

## 3. 静态检查问题（`ruff check --select E,F`）

- 第 10 行：`import heapq` 未使用（`F401`）
- 第 58 行：`now = datetime.now()` 未使用（`F841`）
- 第 34、47、91、110、115、119 行：行宽超过 88 字符（`E501`）
