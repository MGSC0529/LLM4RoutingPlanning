"""班级团建行程规划 AI for OR Agent — Streamlit 可视化交互前端。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import plotly.graph_objects as go
import streamlit as st

from src.agent.orchestrator import TeamBuildingAgent
from src.agent.tools import PlanningSession, execute_tool
from src.config import settings
from src.models.schemas import ItineraryResult, minutes_to_hhmm
from src.services.amap_service import AmapService

st.set_page_config(
    page_title="清华深研院 · 班级团建 AI for OR 规划助手",
    page_icon="🧭",
    layout="wide",
)

CATEGORY_CN = {
    "lunch": "午餐聚餐",
    "dinner": "晚餐聚餐",
    "icebreak": "集体破冰",
    "entertainment": "室内娱乐",
    "outdoor": "户外景点",
    "leisure": "休闲看展",
}

CATEGORY_COLORS = {
    "lunch": "#F59E0B",
    "dinner": "#EF4444",
    "icebreak": "#10B981",
    "entertainment": "#6366F1",
    "outdoor": "#06B6D4",
    "leisure": "#EC4899",
}


def init_state() -> None:
    if "agent" not in st.session_state:
        session = PlanningSession()
        st.session_state.agent = TeamBuildingAgent(session=session)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "你好！我是 **清华大学深圳国际研究生院 · 班级团建 AI for OR 规划助手**。\n\n"
                    "你可以直接把班级微信群的需求粘贴给我，或点击左侧栏的 **「答辩三幕剧」** 一键体验：\n"
                    "1. 多人群体偏好 + Max-Min 公平性精确求解（OR-Tools Group OPTW）\n"
                    "2. 预算/时间冲突时的**弹性松弛无解诊断与折中协商**\n"
                    "3. 雨天/临时加人等 **What-If 动态重排** 与微信群通知一键生成"
                ),
            }
        ]


def build_gantt_chart(res: ItineraryResult, start_min: int, depot_name: str) -> go.Figure:
    base_day = datetime(2026, 12, 5, 0, 0)
    fig = go.Figure()

    for s in res.stops:
        t_start = base_day + timedelta(minutes=s.arrival_min)
        t_end = base_day + timedelta(minutes=s.departure_min)
        cat_label = CATEGORY_CN.get(s.category, s.category)
        color = CATEGORY_COLORS.get(s.category, "#3B82F6")
        fig.add_trace(
            go.Bar(
                x=[(t_end - t_start).total_seconds() * 1000],
                y=[f"{s.order}. {s.venue_name}"],
                base=[t_start],
                orientation="h",
                marker_color=color,
                name=cat_label,
                text=f"{s.arrival_time}-{s.departure_time} | ¥{s.cost_per_person:.0f}",
                textposition="inside",
                hovertemplate=(
                    f"<b>{s.venue_name}</b> ({cat_label})<br>"
                    f"时段：{s.arrival_time} - {s.departure_time} ({s.duration_min}分钟)<br>"
                    f"上段路程：{s.transit_from_prev_min:.0f} 分钟 (交通约 ¥{s.transit_cost_from_prev:.1f})<br>"
                    f"人均活动费：¥{s.cost_per_person:.0f}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"最优团建日程时间轴（{minutes_to_hhmm(start_min)} 从{depot_name}出发 → {res.return_to_depot_time} 返回）",
        xaxis=dict(type="date", tickformat="%H:%M", title="时间"),
        yaxis=dict(autorange="reversed", title=""),
        height=340,
        margin=dict(l=10, r=20, t=45, b=30),
        barmode="overlay",
    )
    return fig


def build_route_map(res: ItineraryResult, depot_name: str, depot_lng: float, depot_lat: float) -> go.Figure:
    lats = [depot_lat] + [s.lat for s in res.stops] + [depot_lat]
    lngs = [depot_lng] + [s.lng for s in res.stops] + [depot_lng]
    labels = (
        [f"起/终点：{depot_name}"]
        + [f"{s.order}. {s.venue_name} ({s.arrival_time}-{s.departure_time})" for s in res.stops]
        + [f"返回：{depot_name} ({res.return_to_depot_time})"]
    )
    sizes = [16] + [14] * len(res.stops) + [12]
    colors = ["#DC2626"] + [CATEGORY_COLORS.get(s.category, "#2563EB") for s in res.stops] + ["#DC2626"]

    fig = go.Figure()
    # 路线连线
    fig.add_trace(
        go.Scattermapbox(
            lat=lats,
            lon=lngs,
            mode="lines",
            line=dict(width=3, color="#2563EB"),
            name="团建路线",
            hoverinfo="none",
        )
    )
    # 节点标记
    fig.add_trace(
        go.Scattermapbox(
            lat=lats[:-1],
            lon=lngs[:-1],
            mode="markers+text",
            marker=dict(size=sizes[:-1], color=colors[:-1]),
            text=["校"] + [str(s.order) for s in res.stops],
            textposition="top right",
            hovertext=labels[:-1],
            hoverinfo="text",
            name="活动地点",
        )
    )

    center_lat = sum(lats[:-1]) / len(lats[:-1])
    center_lng = sum(lngs[:-1]) / len(lngs[:-1])
    fig.update_layout(
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lng),
            zoom=11.8,
        ),
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig


def build_fairness_chart(res: ItineraryResult) -> go.Figure:
    groups = list(res.group_satisfactions.keys())
    scores = list(res.group_satisfactions.values())
    fig = go.Figure(
        data=[
            go.Bar(
                x=groups,
                y=scores,
                marker_color=["#6366F1", "#EC4899", "#10B981"][: len(groups)],
                text=[f"{v:.1f}" for v in scores],
                textposition="outside",
            )
        ]
    )
    fig.add_hline(
        y=res.min_group_satisfaction,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Max-Min 公平底线 Z_min = {res.min_group_satisfaction:.1f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="各兴趣小组累计满意度对比",
        yaxis_title="累计满意度得分",
        height=310,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def build_cost_pie(res: ItineraryResult) -> go.Figure:
    labels = [s.venue_name for s in res.stops] + ["全程交通均摊"]
    values = [s.cost_per_person for s in res.stops] + [res.total_transit_cost]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.42)])
    fig.update_layout(
        title=f"人均费用构成（合计 ¥{res.total_cost_per_person:.1f}）",
        height=310,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def send_user_message(text: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": text})
    with st.spinner("Agent 正在解析需求并调用 OR-Tools 求解..."):
        reply = st.session_state.agent.chat(text)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


# ---------------- 页面主流程 ----------------
init_state()
agent: TeamBuildingAgent = st.session_state.agent
session: PlanningSession = agent.session
req = session.request

# 顶部标题与状态条
st.title("🧭 班级团建行程规划 AI for OR Agent")
status_cols = st.columns(4)
status_cols[0].caption(f"📍 {req.city} · {req.depot.name}")
status_cols[1].caption(
    f"🤖 LLM：{'🟢 在线 (' + agent.model + ')' if agent.is_live_llm else '🟡 离线演示（可在左侧填自己的 Key）'}"
)
status_cols[2].caption(
    f"🗺 高德地图：{'🟢 在线 API' if session.amap.use_live_api else '🟡 离线估算（可选填 Key）'}"
)
status_cols[3].caption("⚙️ 求解器：Google OR-Tools MILP")

# ---------------- 侧边栏：API 配置 + 答辩三幕剧 + 参数微调 ----------------
with st.sidebar:
    with st.expander("🔑 API 配置（访客自带 Key，安全不落盘）", expanded=not agent.is_live_llm):
        st.caption("密钥仅保存在当前浏览器会话内存，不会被记录或分享给他人。留空也可直接体验离线 OR-Tools 演示模式。")
        user_llm_key = st.text_input(
            "LLM API Key（DeepSeek / OpenAI 兼容）",
            value=st.session_state.get("custom_llm_key", ""),
            type="password",
            placeholder="sk-...",
        )
        user_base_url = st.text_input(
            "Base URL",
            value=st.session_state.get("custom_base_url", settings.deepseek_base_url),
            placeholder="https://api.deepseek.com",
        )
        user_model = st.text_input(
            "模型名称（Model）",
            value=st.session_state.get("custom_model", settings.deepseek_model),
            placeholder="deepseek-chat",
        )
        user_amap_key = st.text_input(
            "高德地图 Web 服务 Key（可选）",
            value=st.session_state.get("custom_amap_key", ""),
            type="password",
            placeholder="留空则使用离线距离估算",
        )

        col_save, col_clear = st.columns(2)
        with col_save:
            if st.button("✅ 应用配置", use_container_width=True):
                st.session_state.custom_llm_key = user_llm_key.strip()
                st.session_state.custom_base_url = user_base_url.strip() or settings.deepseek_base_url
                st.session_state.custom_model = user_model.strip() or settings.deepseek_model
                st.session_state.custom_amap_key = user_amap_key.strip()

                effective_amap_key = st.session_state.custom_amap_key or settings.amap_api_key
                effective_llm_key = st.session_state.custom_llm_key or settings.deepseek_api_key

                session.amap = AmapService(api_key=effective_amap_key, use_live_api=bool(effective_amap_key))
                prev_messages = st.session_state.agent.messages
                new_agent = TeamBuildingAgent(
                    session=session,
                    api_key=effective_llm_key,
                    base_url=st.session_state.custom_base_url,
                    model=st.session_state.custom_model,
                )
                new_agent.messages = prev_messages
                st.session_state.agent = new_agent
                st.success("API 配置已生效！")
                st.rerun()
        with col_clear:
            if st.button("🗑️ 清空密钥", use_container_width=True):
                for k in ("custom_llm_key", "custom_amap_key", "custom_base_url", "custom_model"):
                    st.session_state.pop(k, None)
                session.amap = AmapService(api_key=settings.amap_api_key, use_live_api=bool(settings.amap_api_key))
                st.session_state.agent = TeamBuildingAgent(session=session)
                st.rerun()

    st.divider()
    st.header("📍 城市与出发点")
    input_city = st.text_input("团建城市", value=req.city, placeholder="如：深圳市、北京市、上海市、杭州市")
    input_depot = st.text_input("集合出发点", value=req.depot.name, placeholder="如：清华大学深圳国际研究生院")
    if st.button("📍 更新城市与出发点", use_container_width=True):
        with st.spinner("正在定位出发点并加载当地候选地点池..."):
            upd_res = json.loads(
                execute_tool(
                    session,
                    "update_planning_constraints",
                    {"city": input_city.strip(), "depot_name": input_depot.strip()},
                )
            )
        note = upd_res.get("city_switch_note")
        if note:
            st.info(note)
        st.rerun()

    st.divider()
    st.header("🎬 答辩三幕剧一键演示")
    if st.button("第一幕：初始群聊生成最优方案", use_container_width=True):
        send_user_message(
            "全班35人，本周六9点在清华大学深圳国际研究生院出发，晚上8点前回校，人均预算160元以内，兼顾硬核密室派、拍照派和躺平派，帮我们规划最优团建行程！"
        )
        st.rerun()

    if st.button("第二幕：预算砍到90元触发无解协商", use_container_width=True):
        send_user_message("班费紧张，人均预算砍到90元，但海岸城烤肉和超级密室逃脱一个都不能少！")
        st.rerun()

    if st.button("第三幕：突发大雨重排 + 微信群通知", use_container_width=True):
        # 若上一幕处于无解，先恢复合理预算并切雨天
        if session.request.budget_per_person < 120:
            execute_tool(
                session,
                "update_planning_constraints",
                {"budget_per_person": 160.0, "must_visit_ids": []},
            )
        send_user_message("坏了，天气预报周六下午有暴雨，取消所有室外活动重新规划，并生成一版可直接发班级微信群的团建通知！")
        st.rerun()

    st.divider()
    st.header("🎛️ 模型参数微调")
    num_students = st.slider("参与人数 N", 10, 80, int(req.num_students), step=5)
    budget = st.slider("人均预算 B（元）", 60, 350, int(req.budget_per_person), step=10)
    weather = st.radio(
        "天气状况",
        options=["sunny", "rainy"],
        format_func=lambda x: "☀️ 晴天（室内外皆可）" if x == "sunny" else "🌧️ 雨天（禁用室外）",
        index=0 if req.weather == "sunny" else 1,
    )
    beta_fair = st.slider("公平性权重 β (Max-Min)", 0.0, 3.0, float(req.weights.beta), step=0.2)
    delta_cost = st.slider("省钱权重 δ", 0.0, 0.2, float(req.weights.delta), step=0.01)

    if st.button("⚙️ 应用参数并直接求解", type="primary", use_container_width=True):
        execute_tool(
            session,
            "update_planning_constraints",
            {
                "num_students": num_students,
                "budget_per_person": float(budget),
                "weather": weather,
                "beta": beta_fair,
                "delta": delta_cost,
            },
        )
        execute_tool(session, "run_itinerary_optimizer", {})
        st.rerun()

# ---------------- 主体双栏布局 ----------------
left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.subheader("💬 Agent 交互对话")
    chat_box = st.container(height=540)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_prompt = st.chat_input("输入班级团建需求、追问 What-If 或采纳折中方案...")
    if user_prompt:
        send_user_message(user_prompt)
        st.rerun()

    if session.tool_logs:
        with st.expander(f"🔍 查看最近工具调用记录（共 {len(session.tool_logs)} 次）", expanded=False):
            for log in reversed(session.tool_logs[-6:]):
                st.markdown(f"**Tool**: `{log['tool']}`")
                st.code(json.dumps(log["args"], ensure_ascii=False, indent=2), language="json")

with right_col:
    st.subheader("📊 运筹优化决策看板")
    res = session.last_result
    inf = session.last_infeasibility

    if res is None:
        st.info("👈 请在左侧输入需求，或点击侧边栏「答辩三幕剧」/「应用参数并直接求解」查看精确优化结果。")
    elif res.status in ("OPTIMAL", "FEASIBLE"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "人均总花费",
            f"¥{res.total_cost_per_person:.1f}",
            f"预算 ¥{req.budget_per_person:.0f}",
        )
        m2.metric("加权总满意度", f"{res.weighted_satisfaction:.1f}")
        m3.metric("最弱小组 Z_min", f"{res.min_group_satisfaction:.1f}")
        m4.metric("总通勤 / 求解耗时", f"{res.total_transit_min:.0f} min", f"{res.solve_time_sec:.3f}s ({res.solver_name})")

        tab1, tab2, tab3, tab4 = st.tabs(["🗓 行程时间轴", "🗺 路线地图", "⚖️ 公平性与预算", "📢 微信群通知"])

        with tab1:
            st.plotly_chart(
                build_gantt_chart(res, req.start_time_min, req.depot.name),
                use_container_width=True,
            )
            table_rows = [
                {
                    "序号": s.order,
                    "时段": f"{s.arrival_time} - {s.departure_time}",
                    "活动地点": s.venue_name,
                    "品类": CATEGORY_CN.get(s.category, s.category),
                    "室内外": "室外" if s.is_outdoor else "室内",
                    "上段路程(分)": s.transit_from_prev_min,
                    "人均费用(元)": s.cost_per_person,
                }
                for s in res.stops
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

        with tab2:
            st.plotly_chart(
                build_route_map(res, req.depot.name, req.depot.lng, req.depot.lat),
                use_container_width=True,
            )
            st.caption(f"路网耗时来源：`{session.last_distance_source}` | 返程耗时：{res.return_transit_min:.0f} 分钟")

        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_fairness_chart(res), use_container_width=True)
            with c2:
                st.plotly_chart(build_cost_pie(res), use_container_width=True)

        with tab4:
            if not session.last_notice:
                if st.button("一键生成微信群团建通知"):
                    execute_tool(session, "generate_wechat_notice", {})
                    st.rerun()
            if session.last_notice:
                st.code(session.last_notice, language="text")
    else:
        st.error("⚠️ 当前约束组合在 OR-Tools 中无可行解（INFEASIBLE）")
        if inf:
            st.warning(inf.summary)
            st.markdown("### 🩺 弹性松弛诊断推荐的折中方案")
            for idx, opt in enumerate(inf.compromise_options):
                with st.container(border=True):
                    st.markdown(f"**{opt.option_name}**")
                    st.write(f"调整策略：{opt.strategy_description}")
                    if opt.itinerary:
                        st.write(
                            f"预计人均：`¥{opt.itinerary.total_cost_per_person:.1f}` | "
                            f"加权满意度：`{opt.itinerary.weighted_satisfaction:.1f}` | "
                            f"最弱小组：`{opt.itinerary.min_group_satisfaction:.1f}`"
                        )
                        st.write("行程：" + " → ".join(s.venue_name for s in opt.itinerary.stops))
                        if st.button(f"✅ 采纳{opt.option_name[:4]}", key=f"adopt_{idx}"):
                            if opt.budget_slack > 0:
                                req.budget_per_person += opt.budget_slack
                            if opt.dropped_must_visit:
                                req.must_visit_ids = []
                            session.last_result = opt.itinerary
                            session.last_infeasibility = None
                            st.rerun()
