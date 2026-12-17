"""DeepSeek Agent 工具箱：将高德地图与 OR-Tools 求解器封装为标准 Function Calling Tools。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.models.schemas import (
    CategoryBound,
    InfeasibilityReport,
    InterestGroup,
    ItineraryResult,
    Location,
    PlanningRequest,
    Venue,
    hhmm_to_minutes,
    minutes_to_hhmm,
)
from src.services.amap_service import (
    AmapService,
    compute_amap_group_scores,
    load_sample_venues,
)
from src.solver.optw_solver import diagnose_and_recover, solve_group_optw


@dataclass
class PlanningSession:
    """单次对话的团建规划状态容器。"""

    request: PlanningRequest = field(default_factory=PlanningRequest)
    venues: List[Venue] = field(default_factory=load_sample_venues)
    amap: AmapService = field(default_factory=AmapService)
    last_result: Optional[ItineraryResult] = None
    last_infeasibility: Optional[InfeasibilityReport] = None
    last_comparison: Optional[Dict[str, Any]] = None
    last_notice: Optional[str] = None
    last_distance_source: str = ""
    tool_logs: List[Dict[str, Any]] = field(default_factory=list)

    def get_matrices(self, req: Optional[PlanningRequest] = None):
        r = req or self.request
        locs = [r.depot] + [Location(name=v.name, lng=v.lng, lat=v.lat) for v in self.venues]
        time_mat, cost_mat, source = self.amap.get_distance_matrix(
            locs, num_students=r.num_students
        )
        self.last_distance_source = source
        return time_mat, cost_mat


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_available_venues",
            "description": "查询深圳候选团建地点库，获取准确的地点 ID、名称、品类、价格、容量、室内外属性与各小组评分。在设置必去或禁用地点前应先调用本工具核对 ID。",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["lunch", "dinner", "icebreak", "entertainment", "outdoor", "leisure"],
                        "description": "按品类筛选（可选）",
                    },
                    "keyword": {
                        "type": "string",
                        "description": "按名称或标签关键词筛选（可选）",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_planning_constraints",
            "description": "增量更新班级团建的规划约束与目标权重（如人数、预算、出发回校时间、天气、必去/禁用地点、效率与公平权重等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "团建所在城市，如 深圳市、北京市、上海市、杭州市；切换外地城市且配置高德 Key 时会自动拉取当地候选地点"},
                    "target_area": {"type": "string", "description": "指定目标游玩片区/行政区（如 福田区、盐田大梅沙、宝安、大鹏半岛）。传入后会自动清空内置南山点干扰，围绕该片区通过高德重建候选池；传空字符串则恢复默认候选池"},
                    "depot_name": {"type": "string", "description": "集合出发点名称，如 清华大学深圳国际研究生院、清华大学东门"},
                    "num_students": {"type": "integer", "description": "参与团建的学生总人数"},
                    "budget_per_person": {"type": "number", "description": "人均总预算上限（元）"},
                    "start_time": {"type": "string", "description": "出发时间，HH:MM 格式，如 09:00"},
                    "end_time": {"type": "string", "description": "最晚回校时间，HH:MM 格式，如 20:00"},
                    "max_transit_min": {"type": "integer", "description": "全天最大总通勤时间（分钟）"},
                    "weather": {"type": "string", "enum": ["sunny", "rainy"], "description": "天气状况；rainy 自动禁用全部室外活动"},
                    "must_visit_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必去地点 ID 列表（替换原列表；传空数组表示清空）",
                    },
                    "banned_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "禁用地点 ID 列表（替换原列表）",
                    },
                    "include_dinner": {"type": "boolean", "description": "是否强制安排集体晚餐"},
                    "interest_groups": {
                        "type": "array",
                        "description": "自定义班级兴趣小组列表（支持任意数量，如 4 个、5 个小组）。若用户未说明各组人数比例，可省略 weight，系统自动均分 1/K。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "小组名称，如 干饭美食派、户外运动派"},
                                "weight": {"type": "number", "description": "人数占比（可选，如 0.25；留空自动均分）"},
                                "preferred_categories": {
                                    "type": "array",
                                    "items": {
                                        "type": "string",
                                        "enum": ["lunch", "dinner", "icebreak", "entertainment", "outdoor", "leisure"],
                                    },
                                    "description": "该小组最偏好的活动品类列表，用于自动生成差异化满意度评分",
                                },
                                "description": {"type": "string", "description": "偏好简述（可选）"},
                            },
                            "required": ["name"],
                        },
                    },
                    "venue_score_overrides": {
                        "type": "array",
                        "description": "当用户在提示词中明确指定某个地点的满意度评分时使用（0~10分）。若未指定 group_name，则同时覆盖所有当前小组对该地点的评分。",
                        "items": {
                            "type": "object",
                            "properties": {
                                "venue_id": {"type": "string", "description": "地点 ID，如 L4、E1、U1"},
                                "group_name": {"type": "string", "description": "指定兴趣小组名称（可选，留空表示覆盖全部小组）"},
                                "score": {"type": "number", "description": "满意度评分（0~10）"},
                            },
                            "required": ["venue_id", "score"],
                        },
                    },
                    "alpha": {"type": "number", "description": "总满意度权重（默认 1.0）"},
                    "beta": {"type": "number", "description": "Max-Min 公平性权重（默认 0.8，越重视少数派越高）"},
                    "gamma": {"type": "number", "description": "通勤时间惩罚权重（默认 0.03）"},
                    "delta": {"type": "number", "description": "省钱权重（默认 0.02，越想省钱越高）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_amap_pois",
            "description": "调用高德地图 POI 接口搜索深圳任意真实商家/景点，并自动将搜索结果加入本次团建的候选地点池（分配 U1, U2... ID），使其可直接参与 OR-Tools 优化求解或被设为必去地点。",
            "parameters": {
                "type": "object",
                "properties": {
                    "keywords": {"type": "string", "description": "搜索关键词，如 世界之窗、欢乐谷、深圳北站烤肉、南山博物馆"},
                    "category": {
                        "type": "string",
                        "enum": ["lunch", "dinner", "icebreak", "entertainment", "outdoor", "leisure"],
                        "description": "指定加入候选池的活动品类（可选，不传则根据高德分类自动推断）",
                    },
                    "is_outdoor": {"type": "boolean", "description": "是否为室外活动（可选，不传则自动推断）"},
                    "cost_per_person": {"type": "number", "description": "预估人均费用元（可选，不传则使用高德均价或品类默认值）"},
                    "duration_min": {"type": "integer", "description": "预估游玩/用餐时长分钟（可选，默认 90）"},
                    "auto_add": {"type": "boolean", "description": "是否自动将搜到的新地点加入求解器候选池，默认 true"},
                    "limit": {"type": "integer", "description": "返回条数，默认 5"},
                },
                "required": ["keywords"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_itinerary_optimizer",
            "description": "调用 OR-Tools Group OPTW 精确求解器计算最优团建行程。若当前约束无解，自动触发弹性松弛模型诊断冲突并生成折中方案。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_what_if_scenarios",
            "description": "对比两套不同预算、天气或权重假设下的最优团建方案（What-If 敏感性分析）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scenario_a_name": {"type": "string", "description": "方案 A 名称，如 省钱版"},
                    "scenario_a_budget": {"type": "number", "description": "方案 A 人均预算（可选）"},
                    "scenario_a_weather": {"type": "string", "enum": ["sunny", "rainy"]},
                    "scenario_b_name": {"type": "string", "description": "方案 B 名称，如 尽兴版"},
                    "scenario_b_budget": {"type": "number", "description": "方案 B 人均预算（可选）"},
                    "scenario_b_weather": {"type": "string", "enum": ["sunny", "rainy"]},
                },
                "required": ["scenario_a_name", "scenario_b_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_wechat_notice",
            "description": "基于当前最新求解出的最优团建方案，生成排版整齐、可直接粘贴到班级微信群的团建通知与接龙模板。",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_date": {"type": "string", "description": "活动日期，如 本周六（12月5日）"},
                    "contact_person": {"type": "string", "description": "联系人/班长称呼，如 班长"},
                },
            },
        },
    },
]


def execute_tool(session: PlanningSession, name: str, args: Dict[str, Any]) -> str:
    """执行指定工具并返回 JSON 字符串，同时记录日志供前端展示。"""
    result_obj: Any = {}

    if name == "list_available_venues":
        cat = args.get("category")
        kw = (args.get("keyword") or "").strip()
        items = []
        for v in session.venues:
            if cat and v.category != cat:
                continue
            if kw and (kw not in v.name and kw not in v.description and not any(kw in t for t in v.tags)):
                continue
            items.append(
                {
                    "id": v.id,
                    "name": v.name,
                    "category": v.category,
                    "is_outdoor": v.is_outdoor,
                    "cost_per_person": v.cost_per_person,
                    "duration_min": v.duration_min,
                    "capacity": v.capacity,
                    "open_window": f"{minutes_to_hhmm(v.open_time_min)}-{minutes_to_hhmm(v.close_time_min)}",
                    "group_scores": v.group_scores,
                }
            )
        result_obj = {"count": len(items), "venues": items}

    elif name == "update_planning_constraints":
        req = session.request
        city_switch_note = ""
        pool_needs_rebuild = False
        if args.get("city"):
            new_city = str(args["city"]).strip()
            if new_city and new_city != req.city:
                req.city = new_city
                req.target_area = ""
                req.must_visit_ids = []
                req.banned_ids = []
                pool_needs_rebuild = True

        if "target_area" in args and args["target_area"] is not None:
            new_area = str(args["target_area"]).strip()
            if new_area != req.target_area:
                req.target_area = new_area
                req.must_visit_ids = []
                req.banned_ids = []
                pool_needs_rebuild = True

        if pool_needs_rebuild:
            if req.city in ("深圳市", "深圳") and not req.target_area:
                session.venues = load_sample_venues()
                city_switch_note = f"已恢复{req.city}默认候选池（{len(session.venues)} 个地点）。"
            elif session.amap.use_live_api:
                group_names = [g.name for g in req.interest_groups]
                area_label = f"{req.city}·{req.target_area}" if req.target_area else req.city
                city_venues = session.amap.build_city_venues(
                    req.city, group_names=group_names, target_area=req.target_area
                )
                if city_venues:
                    session.venues = city_venues
                    city_switch_note = f"已切换至{area_label}，通过高德实时构建了 {len(city_venues)} 个当地候选点（已清除原南山内置点干扰）。"
                else:
                    city_switch_note = f"已切换至{area_label}，但高德暂未拉取到足够地点，请用 search_amap_pois 补充。"
            else:
                area_label = f"{req.city}·{req.target_area}" if req.target_area else req.city
                city_switch_note = f"已记录目标区域为{area_label}，但当前未配置高德 API Key，无法实时替换候选池。"
        if args.get("depot_name"):
            req.depot = session.amap.geocode(args["depot_name"], city=req.city)
        if args.get("num_students") is not None:
            req.num_students = int(args["num_students"])
        if args.get("budget_per_person") is not None:
            req.budget_per_person = float(args["budget_per_person"])
        if args.get("start_time"):
            req.start_time_min = hhmm_to_minutes(args["start_time"])
        if args.get("end_time"):
            req.end_time_min = hhmm_to_minutes(args["end_time"])
        if args.get("max_transit_min") is not None:
            req.max_transit_min = int(args["max_transit_min"])
        if args.get("weather") in ("sunny", "rainy"):
            req.weather = args["weather"]
        if "must_visit_ids" in args and args["must_visit_ids"] is not None:
            req.must_visit_ids = list(args["must_visit_ids"])
        if "banned_ids" in args and args["banned_ids"] is not None:
            req.banned_ids = list(args["banned_ids"])
        if "include_dinner" in args and args["include_dinner"] is not None:
            req.category_bounds["dinner"] = CategoryBound(
                min_count=1 if args["include_dinner"] else 0, max_count=1
            )
        if args.get("interest_groups"):
            raw_groups = args["interest_groups"]
            k = len(raw_groups)
            provided_weights = [g.get("weight") for g in raw_groups]
            if all(w is not None and float(w) > 0 for w in provided_weights):
                total_w = sum(float(w) for w in provided_weights)
                norm_weights = [float(w) / total_w for w in provided_weights]
            else:
                # 未完整指定比例时，默认所有小组均分 1/K
                norm_weights = [1.0 / k for _ in range(k)]

            new_groups: List[InterestGroup] = []
            pref_map: Dict[str, List[str]] = {}
            for g_item, w_val in zip(raw_groups, norm_weights):
                g_name = str(g_item["name"]).strip()
                if not g_name:
                    continue
                new_groups.append(
                    InterestGroup(
                        name=g_name,
                        weight=round(w_val, 4),
                        description=str(g_item.get("description") or ""),
                    )
                )
                pref_map[g_name] = list(g_item.get("preferred_categories") or [])

            if new_groups:
                req.interest_groups = new_groups
                # 为所有候选地点补充新自定义小组的差异化满意度分
                for v in session.venues:
                    base = (
                        sum(v.group_scores.values()) / len(v.group_scores)
                        if v.group_scores
                        else 7.2
                    )
                    for g in new_groups:
                        if g.name not in v.group_scores:
                            prefs = pref_map.get(g.name, [])
                            if prefs:
                                score = base + 1.5 if v.category in prefs else base - 0.6
                            else:
                                score = base
                            v.group_scores[g.name] = round(max(4.0, min(9.8, score)), 1)
        if args.get("venue_score_overrides"):
            v_map = {v.id: v for v in session.venues}
            for ov in args["venue_score_overrides"]:
                vid = str(ov.get("venue_id", "")).strip()
                if vid not in v_map:
                    continue
                clamped = round(max(0.0, min(10.0, float(ov["score"]))), 1)
                target_group = ov.get("group_name")
                if target_group:
                    v_map[vid].group_scores[str(target_group).strip()] = clamped
                else:
                    for g in req.interest_groups:
                        v_map[vid].group_scores[g.name] = clamped
        if args.get("alpha") is not None:
            req.weights.alpha = float(args["alpha"])
        if args.get("beta") is not None:
            req.weights.beta = float(args["beta"])
        if args.get("gamma") is not None:
            req.weights.gamma = float(args["gamma"])
        if args.get("delta") is not None:
            req.weights.delta = float(args["delta"])

        result_obj = {
            "status": "updated",
            "city_switch_note": city_switch_note,
            "current_request": {
                "city": req.city,
                "depot": req.depot.name,
                "num_students": req.num_students,
                "budget_per_person": req.budget_per_person,
                "time_window": f"{minutes_to_hhmm(req.start_time_min)} - {minutes_to_hhmm(req.end_time_min)}",
                "weather": req.weather,
                "must_visit_ids": req.must_visit_ids,
                "banned_ids": req.banned_ids,
                "weights": req.weights.model_dump(),
            },
        }

    elif name == "search_amap_pois":
        kw = args.get("keywords", "")
        limit = int(args.get("limit", 5))
        auto_add = args.get("auto_add", True)
        pois = session.amap.search_pois(kw, city=session.request.city, limit=limit)

        enriched_pois = []
        existing_names = {v.name for v in session.venues}
        user_cat = args.get("category")
        user_outdoor = args.get("is_outdoor")
        user_cost = args.get("cost_per_person")
        user_dur = args.get("duration_min")

        added_count = 0
        for p in pois:
            if p.get("source") == "local_sample" and p.get("id"):
                enriched_pois.append(p)
                continue

            poi_name = p.get("name", "").strip()
            if not poi_name:
                continue

            # 若已在候选池中，直接复用已有 ID
            matched_existing = next((v for v in session.venues if v.name == poi_name), None)
            if matched_existing is not None:
                enriched_pois.append(
                    {**p, "id": matched_existing.id, "category": matched_existing.category, "in_pool": True}
                )
                continue

            if auto_add and added_count < 3:
                poi_type = str(p.get("type", ""))
                # 自动推断品类与室内外属性
                if user_cat:
                    cat = user_cat
                elif "餐饮" in poi_type or "火锅" in poi_name or "烤肉" in poi_name or "餐厅" in poi_name:
                    cat = "lunch"
                elif "公园" in poi_type or "风景名胜" in poi_type or "公园" in poi_name or "山" in poi_name or "谷" in poi_name:
                    cat = "outdoor"
                elif "博物馆" in poi_type or "美术馆" in poi_type or "展" in poi_name or "商场" in poi_type:
                    cat = "leisure"
                elif "桌游" in poi_name or "轰趴" in poi_name:
                    cat = "icebreak"
                else:
                    cat = "entertainment"

                if user_outdoor is not None:
                    outdoor = bool(user_outdoor)
                else:
                    outdoor = cat == "outdoor" or "风景名胜" in poi_type or "公园" in poi_type

                cost = float(user_cost) if user_cost is not None else float(p.get("cost_per_person") or 60.0)
                dur = int(user_dur) if user_dur is not None else (80 if cat in ("lunch", "dinner") else 100)
                if cat == "lunch":
                    open_m, close_m = 660, 820
                elif cat == "dinner":
                    open_m, close_m = 1020, 1150
                else:
                    open_m, close_m = 540, 1110

                # 生成唯一 ID: U1, U2, ...
                u_idx = sum(1 for v in session.venues if v.id.startswith("U")) + 1
                new_id = f"U{u_idx}"
                new_venue = Venue(
                    id=new_id,
                    name=poi_name,
                    category=cat,  # type: ignore[arg-type]
                    is_outdoor=outdoor,
                    lng=float(p["lng"]),
                    lat=float(p["lat"]),
                    address=str(p.get("address") or ""),
                    capacity=80,
                    cost_per_person=cost,
                    duration_min=dur,
                    open_time_min=open_m,
                    close_time_min=close_m,
                    group_scores=compute_amap_group_scores(
                        cat,
                        p.get("rating"),
                        [g.name for g in session.request.interest_groups],
                    ),
                    tags=["高德实时搜索", cat],
                    description=f"由高德地图实时搜索加入（{poi_type or '自定义地点'}）",
                )
                session.venues.append(new_venue)
                existing_names.add(poi_name)
                added_count += 1
                enriched_pois.append(
                    {
                        **p,
                        "id": new_id,
                        "category": cat,
                        "is_outdoor": outdoor,
                        "cost_per_person": cost,
                        "duration_min": dur,
                        "in_pool": True,
                    }
                )
            else:
                enriched_pois.append({**p, "in_pool": False})

        result_obj = {
            "keywords": kw,
            "added_to_pool": added_count,
            "pois": enriched_pois,
        }

    elif name == "run_itinerary_optimizer":
        time_mat, cost_mat = session.get_matrices()
        res = solve_group_optw(session.request, session.venues, time_mat, cost_mat)
        session.last_result = res
        session.last_infeasibility = None

        if res.status in ("OPTIMAL", "FEASIBLE"):
            result_obj = {
                "status": res.status,
                "solver": res.solver_name,
                "solve_time_sec": res.solve_time_sec,
                "distance_source": session.last_distance_source,
                "total_cost_per_person": res.total_cost_per_person,
                "total_activity_cost": res.total_activity_cost,
                "total_transit_cost": res.total_transit_cost,
                "total_transit_min": res.total_transit_min,
                "return_to_depot_time": res.return_to_depot_time,
                "weighted_satisfaction": res.weighted_satisfaction,
                "min_group_satisfaction": res.min_group_satisfaction,
                "group_satisfactions": res.group_satisfactions,
                "stops": [
                    {
                        "order": s.order,
                        "id": s.venue_id,
                        "name": s.venue_name,
                        "category": s.category,
                        "time": f"{s.arrival_time}-{s.departure_time}",
                        "cost": s.cost_per_person,
                        "transit_min": s.transit_from_prev_min,
                    }
                    for s in res.stops
                ],
            }
        else:
            report = diagnose_and_recover(session.request, session.venues, time_mat, cost_mat)
            session.last_infeasibility = report
            result_obj = {
                "status": "INFEASIBLE",
                "diagnosis_summary": report.summary,
                "min_budget_slack": report.min_budget_slack,
                "min_time_slack_min": report.min_time_slack_min,
                "dropped_must_visit": report.dropped_must_visit,
                "compromise_options": [
                    {
                        "option_name": opt.option_name,
                        "strategy": opt.strategy_description,
                        "cost_per_person": opt.itinerary.total_cost_per_person if opt.itinerary else None,
                        "weighted_satisfaction": opt.itinerary.weighted_satisfaction if opt.itinerary else None,
                        "min_group_satisfaction": opt.itinerary.min_group_satisfaction if opt.itinerary else None,
                        "stops": [s.venue_name for s in opt.itinerary.stops] if opt.itinerary else [],
                    }
                    for opt in report.compromise_options
                ],
            }

    elif name == "compare_what_if_scenarios":
        req_a = session.request.model_copy(deep=True)
        req_b = session.request.model_copy(deep=True)
        if args.get("scenario_a_budget") is not None:
            req_a.budget_per_person = float(args["scenario_a_budget"])
        if args.get("scenario_a_weather") in ("sunny", "rainy"):
            req_a.weather = args["scenario_a_weather"]
        if args.get("scenario_b_budget") is not None:
            req_b.budget_per_person = float(args["scenario_b_budget"])
        if args.get("scenario_b_weather") in ("sunny", "rainy"):
            req_b.weather = args["scenario_b_weather"]

        time_mat, cost_mat = session.get_matrices()
        res_a = solve_group_optw(req_a, session.venues, time_mat, cost_mat)
        res_b = solve_group_optw(req_b, session.venues, time_mat, cost_mat)

        comp = {
            args["scenario_a_name"]: {
                "status": res_a.status,
                "budget_limit": req_a.budget_per_person,
                "weather": req_a.weather,
                "cost_per_person": res_a.total_cost_per_person,
                "weighted_satisfaction": res_a.weighted_satisfaction,
                "min_group_satisfaction": res_a.min_group_satisfaction,
                "stops": [s.venue_name for s in res_a.stops],
            },
            args["scenario_b_name"]: {
                "status": res_b.status,
                "budget_limit": req_b.budget_per_person,
                "weather": req_b.weather,
                "cost_per_person": res_b.total_cost_per_person,
                "weighted_satisfaction": res_b.weighted_satisfaction,
                "min_group_satisfaction": res_b.min_group_satisfaction,
                "stops": [s.venue_name for s in res_b.stops],
            },
        }
        session.last_comparison = comp
        result_obj = comp

    elif name == "generate_wechat_notice":
        res = session.last_result
        if not res or res.status not in ("OPTIMAL", "FEASIBLE") or not res.stops:
            result_obj = {"error": "当前还没有可用的最优行程，请先运行 run_itinerary_optimizer。"}
        else:
            event_date = args.get("event_date") or "本周六"
            contact = args.get("contact_person") or "班长"
            req = session.request
            lines = [
                f"【班级团建活动通知】{event_date} 深圳团建行程来啦！",
                f"📍 集合地点：{req.depot.name}（{minutes_to_hhmm(req.start_time_min)} 准时出发）",
                f"👥 预计人数：{req.num_students} 人 | 🌤 天气预案：{'室内雨天方案' if req.weather == 'rainy' else '晴天方案'}",
                f"💰 预计人均：约 {res.total_cost_per_person:.0f} 元（活动 {res.total_activity_cost:.0f} 元 + 交通 {res.total_transit_cost:.0f} 元，低于预算 {req.budget_per_person:.0f} 元）",
                "",
                "🗓 行程安排：",
            ]
            for s in res.stops:
                lines.append(
                    f"  {s.order}. {s.arrival_time}-{s.departure_time}  {s.venue_name}（人均约 {s.cost_per_person:.0f} 元）"
                )
            lines.append(f"  🏁 预计 {res.return_to_depot_time} 安全返回 {req.depot.name}")
            lines.append("")
            lines.append(f"请大家在下方接龙报名，有特殊饮食或时间问题随时私聊 {contact}～")
            lines.append("#接龙 参加团建请报名：\n1. ")
            notice = "\n".join(lines)
            session.last_notice = notice
            result_obj = {"notice": notice}

    else:
        result_obj = {"error": f"未知工具：{name}"}

    session.tool_logs.append({"tool": name, "args": args, "result": result_obj})
    return json.dumps(result_obj, ensure_ascii=False)
