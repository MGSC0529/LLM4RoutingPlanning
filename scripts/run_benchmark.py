"""运筹学课程报告实验脚本：预算敏感性分析、效率-公平 Pareto 前沿与晴雨对比。"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.graph_objects as go

from src.config import OUTPUTS_DIR
from src.models.schemas import Location, ObjectiveWeights, PlanningRequest
from src.services.amap_service import AmapService, load_sample_venues
from src.solver.optw_solver import solve_group_optw


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    venues = load_sample_venues()
    base_req = PlanningRequest()
    locs = [base_req.depot] + [Location(name=v.name, lng=v.lng, lat=v.lat) for v in venues]
    amap = AmapService(api_key="", use_live_api=False)
    time_mat, cost_mat, _ = amap.get_distance_matrix(locs, num_students=base_req.num_students)

    # 实验 1：预算敏感性分析（80 元 ~ 260 元，晴天 vs 雨天）
    budgets = list(range(80, 261, 20))
    budget_rows = []
    for weather in ("sunny", "rainy"):
        for b in budgets:
            req = base_req.model_copy(deep=True)
            req.budget_per_person = float(b)
            req.weather = weather
            res = solve_group_optw(req, venues, time_mat, cost_mat)
            budget_rows.append(
                {
                    "weather": weather,
                    "budget": b,
                    "status": res.status,
                    "actual_cost": res.total_cost_per_person,
                    "weighted_sat": res.weighted_satisfaction,
                    "min_group_sat": res.min_group_satisfaction,
                    "num_stops": len(res.stops),
                    "solve_time_sec": res.solve_time_sec,
                }
            )

    csv_path = OUTPUTS_DIR / "budget_sensitivity.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(budget_rows[0].keys()))
        writer.writeheader()
        writer.writerows(budget_rows)

    fig_budget = go.Figure()
    for weather, label, color in (("sunny", "晴天方案", "#2563EB"), ("rainy", "雨天室内方案", "#10B981")):
        sub = [r for r in budget_rows if r["weather"] == weather and r["status"] in ("OPTIMAL", "FEASIBLE")]
        fig_budget.add_trace(
            go.Scatter(
                x=[r["budget"] for r in sub],
                y=[r["weighted_sat"] for r in sub],
                mode="lines+markers",
                name=f"{label} - 加权满意度",
                line=dict(color=color, width=3),
            )
        )
        fig_budget.add_trace(
            go.Scatter(
                x=[r["budget"] for r in sub],
                y=[r["min_group_sat"] for r in sub],
                mode="lines+markers",
                name=f"{label} - 最弱小组 Z_min",
                line=dict(color=color, width=2, dash="dash"),
            )
        )
    fig_budget.update_layout(
        title="实验 1：人均预算敏感性分析（晴天 vs 雨天）",
        xaxis_title="人均预算上限 B（元）",
        yaxis_title="满意度得分",
    )
    fig_budget.write_html(OUTPUTS_DIR / "budget_sensitivity.html")

    # 实验 2：效率 vs 公平性权重 beta 敏感性（Pareto 权衡）
    betas = [0.0, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0]
    pareto_rows = []
    for beta in betas:
        req = base_req.model_copy(deep=True)
        req.budget_per_person = 180.0
        req.weights = ObjectiveWeights(alpha=1.0, beta=beta, gamma=0.02, delta=0.01)
        res = solve_group_optw(req, venues, time_mat, cost_mat)
        pareto_rows.append(
            {
                "beta": beta,
                "weighted_sat": res.weighted_satisfaction,
                "min_group_sat": res.min_group_satisfaction,
                "cost": res.total_cost_per_person,
                "solve_time_sec": res.solve_time_sec,
            }
        )

    fig_pareto = go.Figure()
    fig_pareto.add_trace(
        go.Scatter(
            x=[r["weighted_sat"] for r in pareto_rows],
            y=[r["min_group_sat"] for r in pareto_rows],
            mode="lines+markers+text",
            text=[f"β={r['beta']}" for r in pareto_rows],
            textposition="top center",
            marker=dict(size=10, color="#6366F1"),
        )
    )
    fig_pareto.update_layout(
        title="实验 2：全班总满意度 vs 最弱小组公平性 (Z_min) 权衡曲线",
        xaxis_title="全班加权总满意度",
        yaxis_title="最弱小组满意度 Z_min",
    )
    fig_pareto.write_html(OUTPUTS_DIR / "fairness_pareto.html")

    avg_time = sum(r["solve_time_sec"] for r in budget_rows) / len(budget_rows)
    print(f"基准实验完成！共求解 {len(budget_rows) + len(pareto_rows)} 个实例，平均求解耗时 {avg_time:.3f}s。")
    print(f"结果已导出至：{OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
