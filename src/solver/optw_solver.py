"""OR-Tools MILP 求解引擎：实现群体公平定向问题（Group OPTW）与无解弹性松弛诊断。"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

from ortools.linear_solver import pywraplp

from src.models.schemas import (
    CompromiseOption,
    InfeasibilityReport,
    ItineraryResult,
    Location,
    PlanningRequest,
    ScheduledStop,
    Venue,
    minutes_to_hhmm,
)


def _create_mip_solver(time_limit_ms: int = 10_000) -> Tuple[pywraplp.Solver, str]:
    """按优先级创建 OR-Tools MILP 求解器（SCIP -> CBC -> HIGHS），并静默冗余日志。"""
    for name in ("SCIP", "CBC", "HIGHS"):
        solver = pywraplp.Solver.CreateSolver(name)
        if solver is not None:
            solver.SetTimeLimit(time_limit_ms)
            solver.SuppressOutput()
            return solver, name
    raise RuntimeError("无法初始化 OR-Tools MILP 求解器（SCIP/CBC/HIGHS 均不可用）。")


def _extract_group_score(venue: Venue, group_name: str) -> float:
    """获取某兴趣小组对地点的满意度评分（若缺失则取平均分或 6.0）。"""
    if group_name in venue.group_scores:
        return float(venue.group_scores[group_name])
    if venue.group_scores:
        return sum(venue.group_scores.values()) / len(venue.group_scores)
    return 6.0


def _build_and_solve_core(
    request: PlanningRequest,
    venues: List[Venue],
    time_matrix: Dict[Tuple[int, int], float],
    cost_matrix: Dict[Tuple[int, int], float],
    elastic: bool = False,
    penalties: Optional[Dict[str, float]] = None,
    time_limit_ms: int = 10_000,
) -> Tuple[ItineraryResult, Dict[str, object]]:
    """构建并求解 Group OPTW（支持标准模式与弹性松弛诊断模式）。

    节点编号约定：
    - 0       : 出发点（学校）
    - 1 .. n  : 候选活动 venues[0 .. n-1]
    - n + 1   : 返回点（学校，物理坐标与 0 相同）
    """
    t0 = time.perf_counter()
    solver, solver_name = _create_mip_solver(time_limit_ms=time_limit_ms)
    n = len(venues)
    end_node = n + 1

    # 辅助函数：将 (i, j) 映射到传入的 (n+1)x(n+1) 矩阵索引
    def t_ij(i: int, j: int) -> float:
        jj = 0 if j == end_node else j
        return float(time_matrix[(i, jj)])

    def f_ij(i: int, j: int) -> float:
        jj = 0 if j == end_node else j
        return float(cost_matrix[(i, jj)])

    # 合法有向边集合 A
    arcs: List[Tuple[int, int]] = []
    for i in range(0, n + 1):
        for j in range(1, n + 2):
            if i == j or (i == 0 and j == end_node):
                continue
            arcs.append((i, j))

    # 1. 决策变量
    x: Dict[Tuple[int, int], pywraplp.Variable] = {
        (i, j): solver.BoolVar(f"x_{i}_{j}") for (i, j) in arcs
    }
    y: Dict[int, pywraplp.Variable] = {
        i: solver.BoolVar(f"y_{i}") for i in range(1, n + 1)
    }

    # 时间变量 a_i
    max_return_ub = float(min(1440, request.end_time_min + 360)) if elastic else float(request.end_time_min)
    a: Dict[int, pywraplp.Variable] = {}
    a[0] = solver.NumVar(float(request.start_time_min), float(request.start_time_min), "a_0")
    for idx, v in enumerate(venues, start=1):
        a[idx] = solver.NumVar(float(v.open_time_min), float(v.close_time_min), f"a_{idx}")
    a[end_node] = solver.NumVar(float(request.start_time_min), max_return_ub, f"a_{end_node}")

    z_min = solver.NumVar(0.0, solver.infinity(), "Z_min")

    # 弹性松弛变量（仅 elastic=True 时启用）
    s_budget = solver.NumVar(0.0, solver.infinity(), "s_budget") if elastic else None
    s_time = solver.NumVar(0.0, 360.0, "s_time") if elastic else None
    s_transit = solver.NumVar(0.0, 300.0, "s_transit") if elastic else None
    s_must: Dict[str, pywraplp.Variable] = {}
    s_cat: Dict[str, pywraplp.Variable] = {}

    id_to_idx = {v.id: idx for idx, v in enumerate(venues, start=1)}
    idx_to_venue = {idx: v for idx, v in enumerate(venues, start=1)}

    # 2. 约束条件
    # (1) 起点出发与终点返回
    solver.Add(sum(x[(0, j)] for j in range(1, n + 1)) == 1, "start_flow")
    solver.Add(sum(x[(i, end_node)] for i in range(1, n + 1)) == 1, "end_flow")

    # (2) 流平衡与访问关联
    for i in range(1, n + 1):
        solver.Add(
            sum(x[(i, j)] for j in range(1, n + 2) if (i, j) in x) == y[i],
            f"out_flow_{i}",
        )
        solver.Add(
            sum(x[(j, i)] for j in range(0, n + 1) if (j, i) in x) == y[i],
            f"in_flow_{i}",
        )

    # (3) 时间衔接与子回路消除（紧致 Big-M）
    e_bound = {0: float(request.start_time_min), end_node: float(request.start_time_min)}
    l_bound = {0: float(request.start_time_min), end_node: max_return_ub}
    d_val = {0: 0.0, end_node: 0.0}
    for idx, v in enumerate(venues, start=1):
        e_bound[idx] = float(v.open_time_min)
        l_bound[idx] = float(v.close_time_min)
        d_val[idx] = float(v.duration_min)

    for (i, j) in arcs:
        travel = t_ij(i, j)
        big_m = max(0.0, l_bound[i] + d_val[i] + travel - e_bound[j])
        if big_m > 0:
            solver.Add(
                a[i] + d_val[i] + travel - big_m * (1 - x[(i, j)]) <= a[j],
                f"time_prop_{i}_{j}",
            )
        else:
            solver.Add(a[i] + d_val[i] + travel <= a[j], f"time_prop_{i}_{j}")

    # (4) 回校时间约束（弹性模式下允许 s_time 松弛）
    if elastic:
        solver.Add(a[end_node] <= float(request.end_time_min) + s_time, "return_time_elastic")
    else:
        solver.Add(a[end_node] <= float(request.end_time_min), "return_time")

    # (5) 人均预算与总通勤时间约束
    total_activity_cost_expr = sum(venues[i - 1].cost_per_person * y[i] for i in range(1, n + 1))
    total_transit_cost_expr = sum(f_ij(i, j) * x[(i, j)] for (i, j) in arcs)
    total_cost_expr = total_activity_cost_expr + total_transit_cost_expr
    total_transit_time_expr = sum(t_ij(i, j) * x[(i, j)] for (i, j) in arcs)

    if elastic:
        solver.Add(total_cost_expr <= float(request.budget_per_person) + s_budget, "budget_elastic")
        solver.Add(total_transit_time_expr <= float(request.max_transit_min) + s_transit, "transit_elastic")
    else:
        solver.Add(total_cost_expr <= float(request.budget_per_person), "budget")
        solver.Add(total_transit_time_expr <= float(request.max_transit_min), "transit_cap")

    # (6) 容量、天气与禁用约束（硬约束）
    banned_set = set(request.banned_ids)
    for idx, v in enumerate(venues, start=1):
        if v.capacity < request.num_students:
            solver.Add(y[idx] == 0, f"cap_ban_{idx}")
        elif request.weather == "rainy" and v.is_outdoor:
            solver.Add(y[idx] == 0, f"rain_ban_{idx}")
        elif v.id in banned_set:
            solver.Add(y[idx] == 0, f"user_ban_{idx}")

    # (7) 必去地点约束
    for vid in request.must_visit_ids:
        if vid in id_to_idx:
            idx = id_to_idx[vid]
            if elastic:
                sv = solver.BoolVar(f"s_must_{vid}")
                s_must[vid] = sv
                solver.Add(y[idx] + sv == 1, f"must_elastic_{vid}")
            else:
                solver.Add(y[idx] == 1, f"must_{vid}")

    # (8) 品类上下限约束
    for cat, bound in request.category_bounds.items():
        cat_indices = [idx for idx, v in enumerate(venues, start=1) if v.category == cat]
        if not cat_indices:
            continue
        cat_sum = sum(y[idx] for idx in cat_indices)
        if bound.min_count > 0:
            if elastic:
                sv = solver.NumVar(0.0, float(bound.min_count), f"s_cat_{cat}")
                s_cat[cat] = sv
                solver.Add(cat_sum + sv >= bound.min_count, f"cat_min_elastic_{cat}")
            else:
                solver.Add(cat_sum >= bound.min_count, f"cat_min_{cat}")
        if bound.max_count < len(cat_indices):
            solver.Add(cat_sum <= bound.max_count, f"cat_max_{cat}")

    # (9) 互斥与先后顺序约束（可选）
    for id1, id2 in request.mutually_exclusive_pairs:
        if id1 in id_to_idx and id2 in id_to_idx:
            solver.Add(y[id_to_idx[id1]] + y[id_to_idx[id2]] <= 1, f"excl_{id1}_{id2}")

    for id1, id2 in request.precedence_pairs:
        if id1 in id_to_idx and id2 in id_to_idx:
            i1, i2 = id_to_idx[id1], id_to_idx[id2]
            big_m_prec = max(0.0, l_bound[i1] + d_val[i1] - e_bound[i2])
            solver.Add(
                a[i1] + d_val[i1] <= a[i2] + big_m_prec * (2 - y[i1] - y[i2]),
                f"prec_{id1}_{id2}",
            )

    # (10) Max-Min 公平性线性化
    group_sat_exprs = {}
    for g in request.interest_groups:
        expr = sum(_extract_group_score(venues[i - 1], g.name) * y[i] for i in range(1, n + 1))
        group_sat_exprs[g.name] = expr
        solver.Add(z_min <= expr, f"fairness_{g.name}")

    # 3. 目标函数
    weighted_sat_expr = sum(g.weight * group_sat_exprs[g.name] for g in request.interest_groups)
    w = request.weights

    if not elastic:
        solver.Maximize(
            w.alpha * weighted_sat_expr
            + w.beta * z_min
            - w.gamma * total_transit_time_expr
            - w.delta * total_cost_expr
        )
    else:
        p = penalties or {
            "budget": 1.0,
            "time": 1.5,
            "transit": 0.5,
            "must": 80.0,
            "cat": 120.0,
        }
        penalty_expr = (
            p["budget"] * s_budget
            + p["time"] * s_time
            + p["transit"] * s_transit
            + sum(p["must"] * sv for sv in s_must.values())
            + sum(p["cat"] * sv for sv in s_cat.values())
        )
        # 主目标是最小化违约惩罚，极小权重鼓励高满意度作为平局决胜
        solver.Minimize(penalty_expr - 0.01 * (weighted_sat_expr + z_min))

    # 4. 求解与结果提取
    status_code = solver.Solve()
    elapsed = round(time.perf_counter() - t0, 4)

    status_map = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    }
    status_str = status_map.get(status_code, "ERROR")

    if status_str not in ("OPTIMAL", "FEASIBLE"):
        return (
            ItineraryResult(
                status=status_str,
                solver_name=solver_name,
                solve_time_sec=elapsed,
                message="当前约束组合在求解器中无可行解。",
            ),
            {},
        )

    # 沿着 x_ij 边还原有序路径
    next_map: Dict[int, int] = {}
    for (i, j), var in x.items():
        if var.solution_value() > 0.5:
            next_map[i] = j

    stops: List[ScheduledStop] = []
    curr = 0
    order = 0
    visited_guard = set()
    total_act_cost = 0.0
    total_trans_cost = 0.0
    total_trans_min = 0.0

    while curr in next_map and next_map[curr] != end_node:
        nxt = next_map[curr]
        if nxt in visited_guard:
            break
        visited_guard.add(nxt)
        order += 1
        v = idx_to_venue[nxt]
        arr_min = a[nxt].solution_value()
        dep_min = arr_min + v.duration_min
        tr_min = t_ij(curr, nxt)
        tr_cost = f_ij(curr, nxt)

        total_act_cost += v.cost_per_person
        total_trans_cost += tr_cost
        total_trans_min += tr_min

        stops.append(
            ScheduledStop(
                order=order,
                venue_id=v.id,
                venue_name=v.name,
                category=v.category,
                is_outdoor=v.is_outdoor,
                lng=v.lng,
                lat=v.lat,
                arrival_min=round(arr_min, 1),
                departure_min=round(dep_min, 1),
                arrival_time=minutes_to_hhmm(arr_min),
                departure_time=minutes_to_hhmm(dep_min),
                duration_min=v.duration_min,
                cost_per_person=v.cost_per_person,
                transit_from_prev_min=round(tr_min, 1),
                transit_cost_from_prev=round(tr_cost, 1),
                group_scores={g.name: _extract_group_score(v, g.name) for g in request.interest_groups},
            )
        )
        curr = nxt

    ret_tr_min = t_ij(curr, end_node) if curr != 0 else 0.0
    ret_tr_cost = f_ij(curr, end_node) if curr != 0 else 0.0
    total_trans_min += ret_tr_min
    total_trans_cost += ret_tr_cost
    ret_min = a[end_node].solution_value()

    group_sats: Dict[str, float] = {}
    for g in request.interest_groups:
        sat = sum(_extract_group_score(idx_to_venue[s_idx], g.name) for s_idx in visited_guard)
        group_sats[g.name] = round(sat, 2)

    weighted_sat = round(
        sum(g.weight * group_sats[g.name] for g in request.interest_groups), 2
    )
    min_sat = round(min(group_sats.values()) if group_sats else 0.0, 2)

    result = ItineraryResult(
        status=status_str,
        solver_name=solver_name,
        solve_time_sec=elapsed,
        objective_value=round(solver.Objective().Value(), 3),
        stops=stops,
        return_to_depot_min=round(ret_min, 1),
        return_to_depot_time=minutes_to_hhmm(ret_min),
        return_transit_min=round(ret_tr_min, 1),
        return_transit_cost=round(ret_tr_cost, 1),
        total_activity_cost=round(total_act_cost, 1),
        total_transit_cost=round(total_trans_cost, 1),
        total_cost_per_person=round(total_act_cost + total_trans_cost, 1),
        total_transit_min=round(total_trans_min, 1),
        weighted_satisfaction=weighted_sat,
        min_group_satisfaction=min_sat,
        group_satisfactions=group_sats,
        message=f"求解成功（{solver_name}，耗时 {elapsed:.3f}s），共安排 {len(stops)} 个活动。",
    )

    slacks: Dict[str, object] = {}
    if elastic:
        slacks = {
            "budget": round(s_budget.solution_value(), 2),
            "time": round(s_time.solution_value(), 1),
            "transit": round(s_transit.solution_value(), 1),
            "dropped_must": [vid for vid, sv in s_must.items() if sv.solution_value() > 0.5],
            "unmet_cats": {
                cat: int(round(sv.solution_value()))
                for cat, sv in s_cat.items()
                if sv.solution_value() > 0.5
            },
        }
    return result, slacks


def solve_group_optw(
    request: PlanningRequest,
    venues: List[Venue],
    time_matrix: Dict[Tuple[int, int], float],
    cost_matrix: Dict[Tuple[int, int], float],
) -> ItineraryResult:
    """标准 Group OPTW 精确求解入口。"""
    result, _ = _build_and_solve_core(
        request=request,
        venues=venues,
        time_matrix=time_matrix,
        cost_matrix=cost_matrix,
        elastic=False,
    )
    return result


def diagnose_and_recover(
    request: PlanningRequest,
    venues: List[Venue],
    time_matrix: Dict[Tuple[int, int], float],
    cost_matrix: Dict[Tuple[int, int], float],
) -> InfeasibilityReport:
    """无解诊断与折中方案生成器（基于弹性松弛模型）。"""
    venue_map = {v.id: v.name for v in venues}

    # 1. 基础诊断：寻找最小预算/时间/约束缺口
    base_res, base_slacks = _build_and_solve_core(
        request=request,
        venues=venues,
        time_matrix=time_matrix,
        cost_matrix=cost_matrix,
        elastic=True,
        penalties={"budget": 1.0, "time": 2.0, "transit": 1.0, "must": 100.0, "cat": 150.0},
    )

    if base_res.status not in ("OPTIMAL", "FEASIBLE"):
        return InfeasibilityReport(
            is_diagnosed=False,
            summary="即使放宽预算、回校时间与必去地点仍无可行解，请检查人数容量限制或是否所有候选点均被禁用。",
        )

    b_slack = float(base_slacks.get("budget", 0.0))
    t_slack = float(base_slacks.get("time", 0.0))
    dropped_must = list(base_slacks.get("dropped_must", []))
    unmet_cats = dict(base_slacks.get("unmet_cats", {}))

    options: List[CompromiseOption] = []
    seen_signatures = set()

    def _add_option(opt: CompromiseOption) -> None:
        if opt.itinerary and opt.itinerary.status in ("OPTIMAL", "FEASIBLE"):
            sig = (
                tuple(s.venue_id for s in opt.itinerary.stops),
                round(opt.itinerary.total_cost_per_person, 0),
            )
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                options.append(opt)

    # 策略 A：优先保住必去地点与品类，测算最小需增加的预算/时间
    _, slacks_a = _build_and_solve_core(
        request=request,
        venues=venues,
        time_matrix=time_matrix,
        cost_matrix=cost_matrix,
        elastic=True,
        penalties={"budget": 1.0, "time": 2.0, "transit": 1.0, "must": 500.0, "cat": 800.0},
    )
    if slacks_a:
        add_b = math.ceil(float(slacks_a["budget"]))
        add_t = math.ceil(float(slacks_a["time"]))
        add_tr = math.ceil(float(slacks_a["transit"]))
        drop_a = list(slacks_a["dropped_must"])
        if add_b > 0 or add_t > 0 or add_tr > 0:
            req_a = request.model_copy(deep=True)
            req_a.budget_per_person = request.budget_per_person + add_b
            req_a.end_time_min = min(1440, request.end_time_min + add_t)
            req_a.max_transit_min = request.max_transit_min + add_tr
            req_a.must_visit_ids = [vid for vid in request.must_visit_ids if vid not in drop_a]
            res_a = solve_group_optw(req_a, venues, time_matrix, cost_matrix)
            desc_parts = []
            if add_b > 0:
                desc_parts.append(f"人均预算提高 {add_b} 元（至 {req_a.budget_per_person:.0f} 元）")
            if add_t > 0:
                desc_parts.append(f"回校时间延后 {add_t} 分钟（至 {minutes_to_hhmm(req_a.end_time_min)}）")
            if add_tr > 0:
                desc_parts.append(f"总通勤上限放宽 {add_tr} 分钟")
            if drop_a:
                desc_parts.append("放弃冲突必去点：" + "、".join(venue_map.get(v, v) for v in drop_a))
            _add_option(
                CompromiseOption(
                    option_name="方案 A：保核心活动，适度放宽预算/时间",
                    strategy_description="；".join(desc_parts),
                    budget_slack=float(add_b),
                    time_slack_min=float(add_t),
                    dropped_must_visit=[venue_map.get(v, v) for v in drop_a],
                    itinerary=res_a,
                )
            )

    # 策略 B：严格守住原预算与原时间，允许替换必去地点或放宽非核心品类
    _, slacks_b = _build_and_solve_core(
        request=request,
        venues=venues,
        time_matrix=time_matrix,
        cost_matrix=cost_matrix,
        elastic=True,
        penalties={"budget": 500.0, "time": 500.0, "transit": 200.0, "must": 10.0, "cat": 30.0},
    )
    if slacks_b:
        add_b_b = math.ceil(float(slacks_b["budget"]))
        add_t_b = math.ceil(float(slacks_b["time"]))
        drop_b = list(slacks_b["dropped_must"])
        unmet_b = dict(slacks_b["unmet_cats"])
        req_b = request.model_copy(deep=True)
        req_b.budget_per_person = request.budget_per_person + add_b_b
        req_b.end_time_min = min(1440, request.end_time_min + add_t_b)
        req_b.must_visit_ids = [vid for vid in request.must_visit_ids if vid not in drop_b]
        for cat, deficit in unmet_b.items():
            if cat in req_b.category_bounds:
                req_b.category_bounds[cat].min_count = max(
                    0, req_b.category_bounds[cat].min_count - deficit
                )
        res_b = solve_group_optw(req_b, venues, time_matrix, cost_matrix)
        desc_parts = []
        if drop_b:
            desc_parts.append("替换/取消必去点：" + "、".join(venue_map.get(v, v) for v in drop_b))
        if unmet_b:
            desc_parts.append("放宽品类要求：" + "、".join(f"{k}(-{v})" for k, v in unmet_b.items()))
        if add_b_b > 0:
            desc_parts.append(f"仍需追加预算 {add_b_b} 元")
        if not desc_parts:
            desc_parts.append("严格保持原预算与时间，微调活动组合")
        _add_option(
            CompromiseOption(
                option_name="方案 B：严格守住原预算，优化替换活动",
                strategy_description="；".join(desc_parts),
                budget_slack=float(add_b_b),
                time_slack_min=float(add_t_b),
                dropped_must_visit=[venue_map.get(v, v) for v in drop_b],
                unmet_categories=unmet_b,
                itinerary=res_b,
            )
        )

    # 拼装人类可读的冲突摘要
    reasons = []
    if b_slack > 0:
        reasons.append(f"人均预算存在约 {b_slack:.1f} 元缺口")
    if t_slack > 0:
        reasons.append(f"回校时间存在约 {t_slack:.0f} 分钟缺口")
    if dropped_must:
        names = "、".join(venue_map.get(v, v) for v in dropped_must)
        reasons.append(f"必去地点（{names}）与当前容量/天气/预算/时间窗冲突")
    if unmet_cats:
        reasons.append("品类下限难以同时满足：" + str(unmet_cats))

    summary = "当前需求组合无可行解，核心瓶颈：" + ("；".join(reasons) if reasons else "多条约束同时收紧") + "。"

    return InfeasibilityReport(
        is_diagnosed=True,
        summary=summary,
        min_budget_slack=b_slack,
        min_time_slack_min=t_slack,
        dropped_must_visit=[venue_map.get(v, v) for v in dropped_must],
        unmet_categories=unmet_cats,
        compromise_options=options,
    )
