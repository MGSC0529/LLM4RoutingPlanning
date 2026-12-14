"""DeepSeek Agent 编排器：支持标准 Function Calling 多轮对话与无 Key 离线演示模式。"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.agent.tools import PlanningSession, TOOL_SCHEMAS, execute_tool
from src.config import settings
from src.models.schemas import minutes_to_hhmm


SYSTEM_PROMPT = """你是「清华大学深圳国际研究生院」班级团建行程规划 AI for OR 专家助手。
你的底层接入了高德地图服务与 Google OR-Tools 混合整数线性规划（Group OPTW + 弹性松弛诊断）求解器。

工作原则（必须严格遵守）：
1. **严禁自己心算行程、时间窗和总价**：凡涉及行程排布、费用核算、无解分析或方案对比，必须调用 `run_itinerary_optimizer` 或 `compare_what_if_scenarios` 工具获取精确结果。
2. **先查后设 ID（支持任意新地名）**：
   - 当用户提到活动或地点时，先调用 `list_available_venues` 检查预设候选库；
   - 如果预设库里没有该地名（例如用户随机输入“世界之窗”“深圳博物馆”“某家餐厅”等），**立即调用 `search_amap_pois` 从高德地图搜索**——该工具会自动把搜到的真实地点加入候选池并分配 `U1`/`U2`... ID；
   - 拿到准确 ID 后，再调用 `update_planning_constraints` 设置 `must_visit_ids` 或 `banned_ids`，然后调用 `run_itinerary_optimizer`。
   - 如果用户更换了集合出发点（如“从深圳北站出发”），直接通过 `update_planning_constraints(depot_name=...)` 更新。
3. **无解协商**：若求解器返回 `INFEASIBLE`，结合返回的松弛诊断数据（预算缺口、时间缺口、折中方案），用清晰友好的业务语言向班长解释冲突原因，并列出 2 套量化折中方案供选择。
4. **多轮增量调整与任意多小组支持**：
   - 支持用户随时修改预算、人数、天气（如“突然下雨取消室外”）、目标偏好（更省钱/更公平），修改后立即重新调用求解器并指出与上一版方案的变化。
   - 如果用户指定了自定义兴趣小组（如 4 个、5 个不同偏好群体），调用 `update_planning_constraints(interest_groups=...)` 并为每个小组标注 `preferred_categories`；若用户未给出各组比例，省略 `weight` 让系统默认均分 $1/K$。
   - 如果用户在提示词中明确给出了某个地点的满意度评分（如“给世界之窗打 9.8 分”或“拍照派对密室打 4 分”），调用 `update_planning_constraints(venue_score_overrides=...)` 按用户指定分数覆盖；未提及时系统自动按预标定分或「品类基础偏好分 + 高德商家评分加成」计算。
5. **输出简洁专业**：汇报方案时，清晰列出时间表、人均花费、各兴趣小组满意度与最弱小组保障（Max-Min 公平性）。
"""


class TeamBuildingAgent:
    """班级团建规划 Agent（DeepSeek 在线模式 + 无 Key 离线规则演示兜底）。"""

    def __init__(
        self,
        session: Optional[PlanningSession] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.session = session or PlanningSession()
        self.api_key = (api_key if api_key is not None else settings.deepseek_api_key).strip()
        self.base_url = (base_url or settings.deepseek_base_url).strip()
        self.model = (model or settings.deepseek_model).strip()
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._client: Optional[OpenAI] = (
            OpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None
        )

    @property
    def is_live_llm(self) -> bool:
        return self._client is not None

    def chat(self, user_text: str) -> str:
        """处理一轮用户输入，返回 Agent 回复文本。"""
        self.messages.append({"role": "user", "content": user_text})
        if self._client is None:
            reply = self._offline_demo_reply(user_text)
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        # DeepSeek Function Calling 循环（最多 6 步防止死循环）
        try:
            for _ in range(6):
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=self.messages,
                    tools=TOOL_SCHEMAS,
                    tool_choice="auto",
                    temperature=0.2,
                )
                msg = response.choices[0].message
                assistant_dict: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                }
                reasoning = getattr(msg, "reasoning_content", None)
                if reasoning and msg.tool_calls:
                    assistant_dict["reasoning_content"] = reasoning
                if msg.tool_calls:
                    assistant_dict["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                self.messages.append(assistant_dict)

                if not msg.tool_calls:
                    return msg.content or "已完成规划，请查看右侧看板。"

                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                        if not isinstance(args, dict):
                            raise ValueError("工具参数必须是 JSON 对象")
                        tool_output = execute_tool(self.session, tc.function.name, args)
                    except Exception as tool_err:
                        err_obj = {
                            "error": f"工具 `{tc.function.name}` 执行失败（{type(tool_err).__name__}: {tool_err}），请检查参数格式后重试。"
                        }
                        self.session.tool_logs.append(
                            {"tool": tc.function.name, "args": tc.function.arguments, "result": err_obj}
                        )
                        tool_output = json.dumps(err_obj, ensure_ascii=False)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_output,
                        }
                    )

            return "已调用求解器完成计算，请查看右侧方案看板。"
        except Exception as e:
            fallback = self._offline_demo_reply(user_text)
            reply = (
                f"⚠️ **在线 LLM 接口调用失败**（`{type(e).__name__}: {e}`），已自动降级为本地求解演示模式：\n\n"
                + fallback
            )
            self.messages.append({"role": "assistant", "content": reply})
            return reply

    def _offline_demo_reply(self, user_text: str) -> str:
        """当尚未配置 DEEPSEEK_API_KEY 时的本地规则解析与 OR-Tools 闭环演示模式。"""
        updates: Dict[str, Any] = {}

        # 简单正则提取人数、预算、天气、必去关键词
        m_num = re.search(r"(\d{2,3})\s*人", user_text)
        if m_num:
            updates["num_students"] = int(m_num.group(1))

        m_budget = re.search(r"(?:预算|不超过|砍到|人均)[^\d]{0,4}(\d{2,4})", user_text)
        if m_budget:
            updates["budget_per_person"] = float(m_budget.group(1))

        if any(k in user_text for k in ("下雨", "暴雨", "雨天", "取消室外")):
            updates["weather"] = "rainy"
        elif "晴天" in user_text:
            updates["weather"] = "sunny"

        # 必去关键词匹配
        must_ids = list(self.session.request.must_visit_ids)
        if "烤肉" in user_text and "L4" not in must_ids:
            must_ids.append("L4")
        if "密室" in user_text and "E1" not in must_ids:
            must_ids.append("E1")
        if "卡丁车" in user_text and "E2" not in must_ids:
            must_ids.append("E2")
        if "方案A" in user_text or "方案 A" in user_text:
            if self.session.last_infeasibility and self.session.last_infeasibility.compromise_options:
                opt = self.session.last_infeasibility.compromise_options[0]
                updates["budget_per_person"] = (
                    self.session.request.budget_per_person + opt.budget_slack
                )
        elif "方案B" in user_text or "方案 B" in user_text:
            must_ids = []
            updates["must_visit_ids"] = []
        elif must_ids != self.session.request.must_visit_ids:
            updates["must_visit_ids"] = must_ids

        if updates:
            execute_tool(self.session, "update_planning_constraints", updates)

        raw_res = json.loads(execute_tool(self.session, "run_itinerary_optimizer", {}))

        notice_text = ""
        if any(k in user_text for k in ("通知", "微信群", "接龙")) and raw_res.get("status") in ("OPTIMAL", "FEASIBLE"):
            notice_obj = json.loads(execute_tool(self.session, "generate_wechat_notice", {}))
            notice_text = "\n\n---\n**可直接复制的微信群通知：**\n```text\n" + notice_obj.get("notice", "") + "\n```"

        prefix = "*(当前为本地离线演示模式；在 `.env` 填入 `DEEPSEEK_API_KEY` 即可切换 DeepSeek 自然语言推理)*\n\n"
        if raw_res.get("status") in ("OPTIMAL", "FEASIBLE"):
            stop_lines = "\n".join(
                f"- **{s['time']}** {s['name']}（人均 {s['cost']} 元，路程 {s['transit_min']} 分钟）"
                for s in raw_res["stops"]
            )
            return (
                f"{prefix}已通过 **OR-Tools ({raw_res['solver']})** 求得最优团建方案（耗时 {raw_res['solve_time_sec']}s）：\n\n"
                f"{stop_lines}\n"
                f"- **预计 {raw_res['return_to_depot_time']} 返回 {self.session.request.depot.name}**\n\n"
                f"💰 **人均总花费**：`{raw_res['total_cost_per_person']} 元`（活动 {raw_res['total_activity_cost']} + 交通 {raw_res['total_transit_cost']}）\n"
                f"😊 **加权满意度**：`{raw_res['weighted_satisfaction']}` | **最弱小组保障 ($Z_{{\\min}}$)**：`{raw_res['min_group_satisfaction']}`"
                f"{notice_text}"
            )

        opt_lines = "\n".join(
            f"- **{o['option_name']}**：{o['strategy']} → 人均 `{o['cost_per_person']} 元`，加权满意度 `{o['weighted_satisfaction']}`，行程：{' → '.join(o['stops'])}"
            for o in raw_res.get("compromise_options", [])
        )
        return (
            f"{prefix}⚠️ **求解器检测到需求冲突（INFEASIBLE）**\n\n"
            f"{raw_res.get('diagnosis_summary', '')}\n\n"
            f"通过弹性松弛模型，为您自动生成以下量化折中方案：\n{opt_lines}\n\n"
            f"你可以回复「采纳方案A」或「采纳方案B」，也可以在左侧继续调整预算或天气条件。"
        )
