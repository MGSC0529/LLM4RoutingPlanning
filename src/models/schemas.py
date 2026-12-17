"""核心数据契约（Pydantic v2）：打通高德地图、OR-Tools 求解器、DeepSeek Agent 与前端看板。"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


CategoryType = Literal["lunch", "dinner", "icebreak", "entertainment", "outdoor", "leisure"]


def minutes_to_hhmm(minutes: float) -> str:
    """将自 00:00 起的分钟数格式化为 HH:MM。"""
    total = int(round(minutes))
    hours = total // 60
    mins = total % 60
    return f"{hours:02d}:{mins:02d}"


def hhmm_to_minutes(hhmm: str) -> int:
    """将 HH:MM 格式转换为自 00:00 起的分钟数。"""
    parts = hhmm.strip().split(":")
    return int(parts[0]) * 60 + int(parts[1])


class Location(BaseModel):
    """地理位置（高德 GCJ-02 坐标系）。"""

    name: str
    lng: float = Field(..., description="经度")
    lat: float = Field(..., description="纬度")
    address: str = ""


class Venue(BaseModel):
    """候选团建活动/地点节点。"""

    id: str
    name: str
    category: CategoryType
    is_outdoor: bool = False
    lng: float
    lat: float
    address: str = ""
    capacity: int = Field(default=60, ge=1, description="最大接待人数 K_i")
    cost_per_person: float = Field(..., ge=0, description="人均费用 c_i（元）")
    duration_min: int = Field(..., ge=15, description="游玩/用餐时长 d_i（分钟）")
    open_time_min: int = Field(..., ge=0, le=1440, description="最早可到达时刻 e_i（分钟）")
    close_time_min: int = Field(..., ge=0, le=1440, description="最晚可到达时刻 l_i（分钟）")
    group_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="各兴趣小组对该地点的满意度评分 s_{g,i}（0~10分）",
    )
    tags: List[str] = Field(default_factory=list)
    description: str = ""


class InterestGroup(BaseModel):
    """班级学生兴趣小组。"""

    name: str
    weight: float = Field(..., gt=0, le=1.0, description="小组人数占比 w_g")
    description: str = ""


class ObjectiveWeights(BaseModel):
    """多目标函数权重 (alpha, beta, gamma, delta)。"""

    alpha: float = Field(default=1.0, ge=0, description="全班加权总满意度权重")
    beta: float = Field(default=0.8, ge=0, description="Max-Min 公平性权重")
    gamma: float = Field(default=0.03, ge=0, description="总通勤时间惩罚权重（每分钟）")
    delta: float = Field(default=0.02, ge=0, description="人均费用惩罚权重（每元）")


class CategoryBound(BaseModel):
    """品类访问数量上下限 [L_c, U_c]。"""

    min_count: int = Field(default=0, ge=0)
    max_count: int = Field(default=10, ge=0)


class PlanningRequest(BaseModel):
    """完整的班级团建规划请求参数（直接驱动 OR-Tools MILP 模型）。"""

    city: str = "深圳市"
    target_area: str = Field(default="", description="指定目标游玩片区/行政区（如 福田区、大梅沙、大鹏）；留空表示不限片区")
    depot: Location = Field(
        default_factory=lambda: Location(
            name="清华大学深圳国际研究生院",
            lng=113.9685,
            lat=22.5920,
            address="深圳市南山区西丽大学城清华校区",
        )
    )
    num_students: int = Field(default=35, ge=2, le=300, description="团建人数 N")
    budget_per_person: float = Field(default=160.0, gt=0, description="人均预算上限 B（元）")
    start_time_min: int = Field(default=540, description="出发时刻 T_start（默认 09:00 = 540）")
    end_time_min: int = Field(default=1200, description="最晚回校时刻 T_end（默认 20:00 = 1200）")
    max_transit_min: int = Field(default=150, ge=10, description="全天最大总通勤时间（分钟）")
    weather: Literal["sunny", "rainy"] = Field(default="sunny", description="天气状态；rainy 自动禁用室外地点")
    interest_groups: List[InterestGroup] = Field(
        default_factory=lambda: [
            InterestGroup(name="硬核团建派", weight=1 / 3, description="喜欢密室逃脱、真人CS、桌游狼人杀、卡丁车"),
            InterestGroup(name="拍照逛吃派", weight=1 / 3, description="喜欢海滨公园、创意园拍照、高颜值餐厅"),
            InterestGroup(name="休闲躺平派", weight=1 / 3, description="喜欢轰趴馆聊天、KTV、轻松不累的室内活动"),
        ]
    )
    category_bounds: Dict[str, CategoryBound] = Field(
        default_factory=lambda: {
            "lunch": CategoryBound(min_count=1, max_count=1),
            "dinner": CategoryBound(min_count=0, max_count=1),
            "icebreak": CategoryBound(min_count=1, max_count=2),
            "entertainment": CategoryBound(min_count=0, max_count=2),
            "outdoor": CategoryBound(min_count=0, max_count=2),
            "leisure": CategoryBound(min_count=0, max_count=2),
        }
    )
    must_visit_ids: List[str] = Field(default_factory=list, description="必去地点 ID 列表")
    banned_ids: List[str] = Field(default_factory=list, description="禁用地点 ID 列表")
    mutually_exclusive_pairs: List[Tuple[str, str]] = Field(
        default_factory=list, description="互斥地点对 (i, j)，至多去其一"
    )
    precedence_pairs: List[Tuple[str, str]] = Field(
        default_factory=list, description="先后顺序对 (i, j)，若都去则 i 必须在 j 之前"
    )
    weights: ObjectiveWeights = Field(default_factory=ObjectiveWeights)


class ScheduledStop(BaseModel):
    """最优行程中的单个停靠节点。"""

    order: int
    venue_id: str
    venue_name: str
    category: str
    is_outdoor: bool
    lng: float
    lat: float
    arrival_min: float
    departure_min: float
    arrival_time: str
    departure_time: str
    duration_min: int
    cost_per_person: float
    transit_from_prev_min: float
    transit_cost_from_prev: float
    group_scores: Dict[str, float] = Field(default_factory=dict)


class ItineraryResult(BaseModel):
    """OR-Tools 求解结果。"""

    status: Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "ERROR"]
    solver_name: str = ""
    solve_time_sec: float = 0.0
    objective_value: float = 0.0
    stops: List[ScheduledStop] = Field(default_factory=list)
    return_to_depot_min: float = 0.0
    return_to_depot_time: str = ""
    return_transit_min: float = 0.0
    return_transit_cost: float = 0.0
    total_activity_cost: float = 0.0
    total_transit_cost: float = 0.0
    total_cost_per_person: float = 0.0
    total_transit_min: float = 0.0
    weighted_satisfaction: float = 0.0
    min_group_satisfaction: float = 0.0
    group_satisfactions: Dict[str, float] = Field(default_factory=dict)
    message: str = ""


class CompromiseOption(BaseModel):
    """无解时自动生成的一套折中恢复方案。"""

    option_name: str
    strategy_description: str
    budget_slack: float = 0.0
    time_slack_min: float = 0.0
    dropped_must_visit: List[str] = Field(default_factory=list)
    unmet_categories: Dict[str, int] = Field(default_factory=dict)
    itinerary: Optional[ItineraryResult] = None


class InfeasibilityReport(BaseModel):
    """弹性松弛无解诊断报告。"""

    is_diagnosed: bool = True
    summary: str
    min_budget_slack: float = 0.0
    min_time_slack_min: float = 0.0
    dropped_must_visit: List[str] = Field(default_factory=list)
    unmet_categories: Dict[str, int] = Field(default_factory=dict)
    compromise_options: List[CompromiseOption] = Field(default_factory=list)
