"""Agent 端到端三幕剧流程单元测试（离线模式）。"""

from src.agent.orchestrator import TeamBuildingAgent
from src.agent.tools import PlanningSession
from src.services.amap_service import AmapService


def test_agent_three_act_demo_flow(tmp_path):
    session = PlanningSession(
        amap=AmapService(api_key="", cache_path=tmp_path / "cache.json", use_live_api=False)
    )
    agent = TeamBuildingAgent(session=session, api_key="")

    # 第一幕：正常规划
    r1 = agent.chat("全班35人，人均预算160元，帮我们规划最优团建行程")
    assert "OR-Tools" in r1
    assert session.last_result is not None
    assert session.last_result.status == "OPTIMAL"

    # 第二幕：极低预算 + 必去烤肉与密室 -> 无解诊断
    r2 = agent.chat("人均预算砍到90元，但海岸城烤肉和密室必去")
    assert "INFEASIBLE" in r2
    assert session.last_infeasibility is not None
    assert len(session.last_infeasibility.compromise_options) >= 1

    # 第三幕：采纳方案B + 预算调整至150元 + 下雨重排 + 生成微信群通知
    r3 = agent.chat("采纳方案B，预算调整到150元，另外周六下雨取消室外，帮我生成微信群通知")
    assert session.last_result is not None
    assert session.last_result.status == "OPTIMAL"
    assert all(not s.is_outdoor for s in session.last_result.stops)
    assert session.last_notice is not None
    assert "清华大学深圳国际研究生院" in session.last_notice


def test_dynamic_amap_poi_added_to_solver_pool(tmp_path, monkeypatch):
    import json
    from src.agent.tools import execute_tool

    amap = AmapService(api_key="", cache_path=tmp_path / "cache.json", use_live_api=False)
    monkeypatch.setattr(
        amap,
        "search_pois",
        lambda keywords, city=None, limit=5: [
            {
                "name": "深圳世界之窗",
                "address": "深圳市南山区深南大道9037号",
                "lng": 113.9742,
                "lat": 22.5349,
                "type": "风景名胜;公园广场;游乐场",
                "cost_per_person": 120.0,
                "rating": "4.7",
                "source": "amap_live",
            }
        ],
    )
    session = PlanningSession(amap=amap)
    res_search = json.loads(execute_tool(session, "search_amap_pois", {"keywords": "世界之窗"}))
    assert res_search["added_to_pool"] == 1
    new_id = res_search["pois"][0]["id"]
    assert new_id == "U1"

    execute_tool(
        session,
        "update_planning_constraints",
        {"budget_per_person": 250.0, "must_visit_ids": [new_id]},
    )
    res_opt = json.loads(execute_tool(session, "run_itinerary_optimizer", {}))
    assert res_opt["status"] == "OPTIMAL"
    assert any(s["name"] == "深圳世界之窗" for s in res_opt["stops"])


def test_five_custom_groups_equal_weights(tmp_path):
    import json
    from src.agent.tools import execute_tool

    amap = AmapService(api_key="", cache_path=tmp_path / "cache.json", use_live_api=False)
    session = PlanningSession(amap=amap)

    groups = [
        {"name": "干饭美食派", "preferred_categories": ["lunch", "dinner"]},
        {"name": "硬核竞技派", "preferred_categories": ["entertainment"]},
        {"name": "户外徒步派", "preferred_categories": ["outdoor"]},
        {"name": "室内破冰派", "preferred_categories": ["icebreak"]},
        {"name": "文艺看展派", "preferred_categories": ["leisure"]},
    ]
    execute_tool(session, "update_planning_constraints", {"interest_groups": groups})
    assert len(session.request.interest_groups) == 5
    for g in session.request.interest_groups:
        assert abs(g.weight - 0.2) < 1e-4

    res_opt = json.loads(execute_tool(session, "run_itinerary_optimizer", {}))
    assert res_opt["status"] == "OPTIMAL"
    assert len(res_opt["group_satisfactions"]) == 5
    assert res_opt["min_group_satisfaction"] == min(res_opt["group_satisfactions"].values())
