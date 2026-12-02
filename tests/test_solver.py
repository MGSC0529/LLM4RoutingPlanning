"""OR-Tools Group OPTW 求解器与弹性松弛诊断单元测试。"""

from src.models.schemas import Location, ObjectiveWeights, PlanningRequest
from src.services.amap_service import AmapService, load_sample_venues
from src.solver.optw_solver import diagnose_and_recover, solve_group_optw


def _prepare_problem():
    venues = load_sample_venues()
    req = PlanningRequest()
    locs = [req.depot] + [Location(name=v.name, lng=v.lng, lat=v.lat) for v in venues]
    amap = AmapService(api_key="", use_live_api=False)
    time_mat, cost_mat, _ = amap.get_distance_matrix(locs, num_students=req.num_students)
    return req, venues, time_mat, cost_mat


def test_normal_group_optw_optimal():
    req, venues, time_mat, cost_mat = _prepare_problem()
    res = solve_group_optw(req, venues, time_mat, cost_mat)

    assert res.status == "OPTIMAL"
    assert len(res.stops) >= 2
    assert res.total_cost_per_person <= req.budget_per_person + 1e-6
    assert res.return_to_depot_min <= req.end_time_min + 1e-6
    assert res.total_transit_min <= req.max_transit_min + 1e-6

    # 校验时间单调递增（无重叠、无子回路）
    prev_dep = req.start_time_min
    for s in res.stops:
        assert s.arrival_min >= prev_dep - 1e-3
        assert s.departure_min >= s.arrival_min
        prev_dep = s.departure_min
    assert res.return_to_depot_min >= prev_dep - 1e-3

    # 校验必须包含 1 个午餐和至少 1 个破冰
    cats = [s.category for s in res.stops]
    assert cats.count("lunch") == 1
    assert cats.count("icebreak") >= 1


def test_fairness_weight_improves_min_group():
    req_eff, venues, time_mat, cost_mat = _prepare_problem()
    req_eff.weights = ObjectiveWeights(alpha=1.0, beta=0.0, gamma=0.01, delta=0.01)
    res_eff = solve_group_optw(req_eff, venues, time_mat, cost_mat)

    req_fair = req_eff.model_copy(deep=True)
    req_fair.weights = ObjectiveWeights(alpha=0.1, beta=3.0, gamma=0.01, delta=0.01)
    res_fair = solve_group_optw(req_fair, venues, time_mat, cost_mat)

    assert res_eff.status == "OPTIMAL"
    assert res_fair.status == "OPTIMAL"
    assert res_fair.min_group_satisfaction >= res_eff.min_group_satisfaction - 1e-6


def test_infeasibility_diagnosis_and_recovery():
    req, venues, time_mat, cost_mat = _prepare_problem()
    # 故意设置极低预算 90 元，但要求必去烤肉(78元) + 密室(75元)
    req.budget_per_person = 90.0
    req.must_visit_ids = ["L4", "E1"]

    res = solve_group_optw(req, venues, time_mat, cost_mat)
    assert res.status == "INFEASIBLE"

    report = diagnose_and_recover(req, venues, time_mat, cost_mat)
    assert report.is_diagnosed is True
    assert report.min_budget_slack > 50.0
    assert len(report.compromise_options) >= 1
    # 至少有一套折中方案成功求得可行行程
    assert any(
        opt.itinerary is not None and opt.itinerary.status in ("OPTIMAL", "FEASIBLE")
        for opt in report.compromise_options
    )


def test_rainy_weather_bans_all_outdoor():
    req, venues, time_mat, cost_mat = _prepare_problem()
    req.weather = "rainy"
    res = solve_group_optw(req, venues, time_mat, cost_mat)

    assert res.status == "OPTIMAL"
    assert all(not s.is_outdoor for s in res.stops)
