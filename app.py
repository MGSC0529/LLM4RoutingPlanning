"""班级团建行程规划 AI for OR Agent — 极简蓝白黄风格 Streamlit Web 应用。"""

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
    page_title="班级团建行程规划助手",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- 极简蓝白黄样式（大面积留白 + 主蓝 + 克制暖黄点缀） ----------------
CUSTOM_CSS = """
<style>
.stApp {
    background-color: #FFFFFF;
    color: #0F172A;
}

[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}

.block-container, [data-testid="stMainBlockContainer"] {
    padding-top: 4.8rem !important;
    padding-bottom: 1.8rem !important;
    max-width: 1380px;
}

/* 极简顶栏 */
.top-title {
    font-size: 1.38rem;
    font-weight: 700;
    color: #1E3A8A;
    margin: 0;
    line-height: 1.3;
}
.top-meta {
    font-size: 0.84rem;
    color: #64748B;
    margin-top: 0.2rem;
}
.accent-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #F59E0B;
    margin-right: 6px;
    vertical-align: middle;
}
.top-divider {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 0.75rem 0 1.1rem 0;
}

/* 极简指标卡片 */
[data-testid="stMetric"] {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
}
[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-size: 0.8rem !important;
    font-weight: 500;
}
[data-testid="stMetricValue"] {
    color: #0F172A !important;
    font-size: 1.35rem !important;
    font-weight: 700;
}

/* 简洁按钮 */
.stButton > button, [data-testid="stPopover"] > button {
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.88rem;
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    color: #1E293B;
}
.stButton > button:hover, [data-testid="stPopover"] > button:hover {
    border-color: #2563EB;
    color: #2563EB;
    background-color: #F8FAFC;
}
.stButton > button[kind="primary"] {
    background-color: #2563EB;
    color: #FFFFFF;
    border: 1px solid #2563EB;
}
.stButton > button[kind="primary"]:hover {
    background-color: #1D4ED8;
    border-color: #1D4ED8;
    color: #FFFFFF;
}

/* 卡片边框 */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 10px;
    border-color: #E2E8F0 !important;
}

/* 清爽下划线式 Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.2rem;
    background-color: transparent;
    border-bottom: 1px solid #E2E8F0;
}
.stTabs [data-baseweb="tab"] {
    padding-left: 0.2rem;
    padding-right: 0.2rem;
    color: #64748B;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    color: #1D4ED8 !important;
    font-weight: 600;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CATEGORY_CN = {
    "lunch": "午餐",
    "dinner": "晚餐",
    "icebreak": "破冰",
    "entertainment": "娱乐",
    "outdoor": "户外",
    "leisure": "休闲",
}

# 克制的蓝白黄色板
CATEGORY_COLORS = {
    "lunch": "#F59E0B",
    "dinner": "#D97706",
    "icebreak": "#2563EB",
    "entertainment": "#1E40AF",
    "outdoor": "#38BDF8",
    "leisure": "#FBBF24",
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
                    "你好，请输入班级团建需求（如人数、预算、时间、偏好或必去地点），"
                    "我会调用 OR-Tools 为你计算最优行程。\n\n"
                    "右上角可点击 **示例** 快速体验典型场景，或点击 **设置** 配置个人 API 密钥及查看当前生效的运筹参数。"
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
        color = CATEGORY_COLORS.get(s.category, "#2563EB")
        text_color = "#0F172A" if color in ("#FBBF24", "#F59E0B", "#38BDF8") else "#FFFFFF"
        fig.add_trace(
            go.Bar(
                x=[(t_end - t_start).total_seconds() * 1000],
                y=[f"{s.order}. {s.venue_name}"],
                base=[t_start],
                orientation="h",
                marker_color=color,
                name=cat_label,
                text=f"{s.arrival_time}-{s.departure_time}  ¥{s.cost_per_person:.0f}",
                textposition="inside",
                insidetextfont=dict(color=text_color, size=12),
                hovertemplate=(
                    f"<b>{s.venue_name}</b>（{cat_label}）<br>"
                    f"时段：{s.arrival_time} - {s.departure_time}（{s.duration_min}分钟）<br>"
                    f"路程：{s.transit_from_prev_min:.0f} 分钟（交通约 ¥{s.transit_cost_from_prev:.1f}）<br>"
                    f"人均费用：¥{s.cost_per_person:.0f}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    fig.update_layout(
        title=dict(
            text=f"{minutes_to_hhmm(start_min)} {depot_name}出发 → {res.return_to_depot_time} 返回",
            font=dict(color="#1E3A8A", size=13),
        ),
        xaxis=dict(type="date", tickformat="%H:%M", title="", gridcolor="#F1F5F9"),
        yaxis=dict(autorange="reversed", title=""),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=8, r=16, t=38, b=24),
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
    sizes = [15] + [13] * len(res.stops) + [11]
    colors = ["#F59E0B"] + ["#2563EB"] * len(res.stops) + ["#F59E0B"]

    # 兼容 Plotly 6.x (Scattermap) 与 Plotly 5.x (Scattermapbox)
    use_new_map = hasattr(go, "Scattermap")
    TraceCls = go.Scattermap if use_new_map else go.Scattermapbox

    fig = go.Figure()
    fig.add_trace(
        TraceCls(
            lat=lats,
            lon=lngs,
            mode="lines",
            line=dict(width=3, color="#2563EB"),
            hoverinfo="none",
        )
    )
    fig.add_trace(
        TraceCls(
            lat=lats[:-1],
            lon=lngs[:-1],
            mode="markers+text",
            marker=dict(size=sizes[:-1], color=colors[:-1]),
            text=["校"] + [str(s.order) for s in res.stops],
            textposition="top right",
            hovertext=labels[:-1],
            hoverinfo="text",
        )
    )

    center_lat = sum(lats[:-1]) / len(lats[:-1])
    center_lng = sum(lngs[:-1]) / len(lngs[:-1])
    map_cfg = dict(
        style="open-street-map",
        center=dict(lat=center_lat, lon=center_lng),
        zoom=11.8,
    )
    layout_kwargs = dict(height=400, margin=dict(l=0, r=0, t=6, b=0), showlegend=False)
    if use_new_map:
        layout_kwargs["map"] = map_cfg
    else:
        layout_kwargs["mapbox"] = map_cfg
    fig.update_layout(**layout_kwargs)
    return fig


def build_fairness_chart(res: ItineraryResult) -> go.Figure:
    groups = list(res.group_satisfactions.keys())
    scores = list(res.group_satisfactions.values())
    palette = ["#1E3A8A", "#2563EB", "#60A5FA", "#38BDF8", "#F59E0B", "#FBBF24"]
    bar_colors = [palette[i % len(palette)] for i in range(len(groups))]
    fig = go.Figure(
        data=[
            go.Bar(
                x=groups,
                y=scores,
                marker_color=bar_colors,
                text=[f"{v:.1f}" for v in scores],
                textposition="outside",
                width=0.48,
            )
        ]
    )
    fig.add_hline(
        y=res.min_group_satisfaction,
        line_dash="dash",
        line_width=2,
        line_color="#F59E0B",
        annotation_text=f"公平底线 Z_min = {res.min_group_satisfaction:.1f}",
        annotation_position="top right",
        annotation_font_color="#B45309",
    )
    fig.update_layout(
        title=dict(text="各兴趣小组满意度", font=dict(color="#1E3A8A", size=13)),
        yaxis=dict(title="", gridcolor="#F1F5F9"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=290,
        margin=dict(l=16, r=16, t=38, b=16),
    )
    return fig


def build_cost_pie(res: ItineraryResult) -> go.Figure:
    labels = [s.venue_name for s in res.stops] + ["全程交通均摊"]
    values = [s.cost_per_person for s in res.stops] + [res.total_transit_cost]
    pie_colors = ["#1E3A8A", "#2563EB", "#60A5FA", "#93C5FD", "#F59E0B", "#FBBF24", "#FDE68A"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.5,
                marker=dict(colors=pie_colors[: len(labels)], line=dict(color="#FFFFFF", width=2)),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=f"人均费用构成（¥{res.total_cost_per_person:.1f}）", font=dict(color="#1E3A8A", size=13)),
        paper_bgcolor="#FFFFFF",
        height=290,
        margin=dict(l=8, r=8, t=38, b=8),
    )
    return fig


def send_user_message(text: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": text})
    with st.spinner("正在解析需求并求解..."):
        reply = st.session_state.agent.chat(text)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


# ---------------- 设置弹窗 ----------------
@st.dialog("系统设置", width="large")
def open_settings_dialog() -> None:
    agent: TeamBuildingAgent = st.session_state.agent
    session: PlanningSession = agent.session
    req = session.request

    tab_api, tab_state = st.tabs(["API 密钥", "当前生效参数（只读）"])

    with tab_api:
        st.caption("密钥仅存于当前浏览器会话内存，不落盘、不共享。留空可直接体验离线 OR-Tools 演示。")
        user_llm_key = st.text_input(
            "LLM API Key（DeepSeek / OpenAI 兼容）",
            value=st.session_state.get("custom_llm_key", ""),
            type="password",
            placeholder="sk-...",
        )
        c1, c2 = st.columns(2)
        with c1:
            user_base_url = st.text_input(
                "Base URL",
                value=st.session_state.get("custom_base_url", settings.deepseek_base_url),
                placeholder="https://api.deepseek.com",
            )
        with c2:
            user_model = st.text_input(
                "模型名称",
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
            if st.button("保存并应用", type="primary", use_container_width=True):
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
                st.rerun()
        with col_clear:
            if st.button("清空自定义密钥", use_container_width=True):
                for k in ("custom_llm_key", "custom_amap_key", "custom_base_url", "custom_model"):
                    st.session_state.pop(k, None)
                session.amap = AmapService(api_key=settings.amap_api_key, use_live_api=bool(settings.amap_api_key))
                st.session_state.agent = TeamBuildingAgent(session=session)
                st.rerun()

    with tab_state:
        st.caption("以下参数由左侧对话中的 Agent 自动解析并同步更新（只读展示，确保对话历史与求解器状态完全一致）。如需修改，请在聊天框直接提出。")

        venue_name_map = {v.id: v.name for v in session.venues}
        must_names = [venue_name_map.get(vid, vid) for vid in req.must_visit_ids]
        ban_names = [venue_name_map.get(vid, vid) for vid in req.banned_ids]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**基础与地理约束**")
            st.dataframe(
                [
                    {"参数项": "团建城市", "当前值": req.city},
                    {"参数项": "目标片区", "当前值": req.target_area or "默认（不限片区）"},
                    {"参数项": "集合出发点", "当前值": req.depot.name},
                    {"参数项": "参与人数 N", "当前值": f"{req.num_students} 人"},
                    {"参数项": "人均预算上限 B", "当前值": f"¥{req.budget_per_person:.0f}"},
                    {
                        "参数项": "出发 / 最晚回校",
                        "当前值": f"{minutes_to_hhmm(req.start_time_min)} - {minutes_to_hhmm(req.end_time_min)}",
                    },
                    {"参数项": "最大总通勤时间", "当前值": f"{req.max_transit_min} 分钟"},
                    {
                        "参数项": "天气状态",
                        "当前值": "晴天（室内外皆可）" if req.weather == "sunny" else "雨天（自动禁用室外）",
                    },
                ],
                use_container_width=True,
                hide_index=True,
            )
        with c2:
            st.markdown("**多目标权重与特殊约束**")
            st.dataframe(
                [
                    {"参数项": "满意度权重 α", "当前值": f"{req.weights.alpha:.2f}"},
                    {"参数项": "公平性权重 β (Max-Min)", "当前值": f"{req.weights.beta:.2f}"},
                    {"参数项": "通勤惩罚权重 γ", "当前值": f"{req.weights.gamma:.3f}"},
                    {"参数项": "费用惩罚权重 δ", "当前值": f"{req.weights.delta:.3f}"},
                    {"参数项": "必去地点", "当前值": "、".join(must_names) if must_names else "无"},
                    {"参数项": "禁用地点", "当前值": "、".join(ban_names) if ban_names else "无"},
                    {"参数项": "当前候选池规模", "当前值": f"{len(session.venues)} 个地点"},
                ],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("**当前兴趣小组与权重分配**")
        st.dataframe(
            [
                {
                    "小组名称": g.name,
                    "权重占比": f"{g.weight * 100:.1f}%",
                    "偏好说明": g.description or "自定义兴趣小组",
                }
                for g in req.interest_groups
            ],
            use_container_width=True,
            hide_index=True,
        )


# ---------------- 页面主流程 ----------------
init_state()
agent: TeamBuildingAgent = st.session_state.agent
session: PlanningSession = agent.session
req = session.request

if st.session_state.get("last_toast"):
    st.toast(st.session_state.pop("last_toast"))

# 极简单行顶栏
h_title, h_demo, h_set, h_run = st.columns([5.2, 0.95, 0.9, 0.95], vertical_alignment="center")
with h_title:
    llm_state = f"在线 ({agent.model})" if agent.is_live_llm else "离线演示"
    amap_state = "高德实时" if session.amap.use_live_api else "离线估算"
    weather_state = "晴天" if req.weather == "sunny" else "雨天"
    st.markdown(
        f"""
        <div class="top-title"><span class="accent-dot"></span>班级团建行程规划助手</div>
        <div class="top-meta">
            {req.city} · {req.depot.name} &nbsp;|&nbsp; {req.num_students}人 · 预算 ¥{req.budget_per_person:.0f} · {weather_state} &nbsp;|&nbsp; LLM：{llm_state} &nbsp;|&nbsp; 地图：{amap_state}
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_demo:
    with st.popover("示例", use_container_width=True):
        st.caption("一键体验典型答辩场景")
        if st.button("1. 初始群聊规划", use_container_width=True):
            send_user_message(
                f"全班35人，本周六9点在{req.depot.name}出发，晚上8点前回校，人均预算160元以内，兼顾不同偏好小组，帮我们规划最优团建行程！"
            )
            st.rerun()
        if st.button("2. 90元冲突协商", use_container_width=True):
            send_user_message("班费紧张，人均预算砍到90元，但海岸城烤肉和超级密室逃脱一个都不能少！")
            st.rerun()
        if st.button("3. 雨天重排与通知", use_container_width=True):
            if session.request.budget_per_person < 120:
                execute_tool(
                    session,
                    "update_planning_constraints",
                    {"budget_per_person": 160.0, "must_visit_ids": []},
                )
            send_user_message("周六下午有暴雨，取消所有室外活动重新规划，并生成一版可直接发班级微信群的团建通知！")
            st.rerun()
with h_set:
    if st.button("设置", use_container_width=True):
        open_settings_dialog()
with h_run:
    if st.button("求解", type="primary", use_container_width=True):
        execute_tool(session, "run_itinerary_optimizer", {})
        st.rerun()

st.markdown('<hr class="top-divider">', unsafe_allow_html=True)

# ---------------- 主体双栏布局 ----------------
left_col, right_col = st.columns([1.0, 1.4], gap="large")

with left_col:
    st.markdown("##### 对话")
    chat_box = st.container(height=540, border=True)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_prompt = st.chat_input("输入团建需求、地名、追问或采纳折中方案...")
    if user_prompt:
        send_user_message(user_prompt)
        st.rerun()

    if session.tool_logs:
        with st.expander(f"工具调用记录（{len(session.tool_logs)}）", expanded=False):
            for log in reversed(session.tool_logs[-6:]):
                st.markdown(f"**`{log['tool']}`**")
                st.code(json.dumps(log["args"], ensure_ascii=False, indent=2), language="json")

with right_col:
    st.markdown("##### 优化方案")
    res = session.last_result
    inf = session.last_infeasibility

    if res is None:
        with st.container(border=True):
            st.caption("在左侧输入需求，或点击右上角「示例」/「求解」生成精确团建方案。")
    elif res.status in ("OPTIMAL", "FEASIBLE"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("人均费用", f"¥{res.total_cost_per_person:.1f}", f"预算 ¥{req.budget_per_person:.0f}")
        m2.metric("加权满意度", f"{res.weighted_satisfaction:.1f}")
        m3.metric("最弱小组 Z_min", f"{res.min_group_satisfaction:.1f}")
        m4.metric("总通勤", f"{res.total_transit_min:.0f} min", f"{res.solve_time_sec:.2f}s")

        tab1, tab2, tab3, tab4 = st.tabs(["行程时间轴", "路线地图", "公平性与预算", "群通知"])

        with tab1:
            st.plotly_chart(
                build_gantt_chart(res, req.start_time_min, req.depot.name),
                use_container_width=True,
            )
            table_rows = [
                {
                    "序号": s.order,
                    "时段": f"{s.arrival_time}-{s.departure_time}",
                    "活动地点": s.venue_name,
                    "品类": CATEGORY_CN.get(s.category, s.category),
                    "环境": "室外" if s.is_outdoor else "室内",
                    "路程(分)": s.transit_from_prev_min,
                    "人均(元)": s.cost_per_person,
                }
                for s in res.stops
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

        with tab2:
            st.plotly_chart(
                build_route_map(res, req.depot.name, req.depot.lng, req.depot.lat),
                use_container_width=True,
            )
            st.caption(f"路网来源：{session.last_distance_source}  |  返程耗时：{res.return_transit_min:.0f} 分钟")

        with tab3:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_fairness_chart(res), use_container_width=True)
            with c2:
                st.plotly_chart(build_cost_pie(res), use_container_width=True)

        with tab4:
            if not session.last_notice:
                if st.button("生成微信群通知", type="primary"):
                    execute_tool(session, "generate_wechat_notice", {})
                    st.rerun()
            if session.last_notice:
                st.code(session.last_notice, language="text")
    else:
        st.error("当前约束组合无可行解（INFEASIBLE）")
        if inf:
            st.warning(inf.summary)
            for idx, opt in enumerate(inf.compromise_options):
                with st.container(border=True):
                    st.markdown(f"**{opt.option_name}**")
                    st.caption(opt.strategy_description)
                    if opt.itinerary:
                        st.write(
                            f"人均 `¥{opt.itinerary.total_cost_per_person:.1f}`  ·  "
                            f"加权满意度 `{opt.itinerary.weighted_satisfaction:.1f}`  ·  "
                            f"最弱小组 `{opt.itinerary.min_group_satisfaction:.1f}`"
                        )
                        st.caption(" → ".join(s.venue_name for s in opt.itinerary.stops))
                        if st.button(f"采纳{opt.option_name[:4]}", type="primary", key=f"adopt_{idx}"):
                            if opt.budget_slack > 0:
                                req.budget_per_person += opt.budget_slack
                            if opt.dropped_must_visit:
                                req.must_visit_ids = []
                            session.last_result = opt.itinerary
                            session.last_infeasibility = None
                            sync_user = f"我已采纳{opt.option_name}（{opt.strategy_description}）。"
                            sync_assistant = (
                                f"好的，已切换至**{opt.option_name}**，当前人均预算上限已同步更新为 `¥{req.budget_per_person:.0f}`，"
                                f"预计人均花费 `¥{opt.itinerary.total_cost_per_person:.1f}`。"
                            )
                            agent.messages.append({"role": "user", "content": sync_user})
                            agent.messages.append({"role": "assistant", "content": sync_assistant})
                            st.session_state.chat_history.append({"role": "user", "content": sync_user})
                            st.session_state.chat_history.append({"role": "assistant", "content": sync_assistant})
                            st.rerun()
