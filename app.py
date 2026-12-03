"""班级团建行程规划 AI for OR Agent — 蓝白黄现代风格 Streamlit Web 应用。"""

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
    page_title="班级团建 AI for OR 规划助手",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- 蓝白黄配色体系 & 全局样式 ----------------
CUSTOM_CSS = """
<style>
/* 全局画布：极浅冰白背景 */
.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

/* 隐藏空白侧边栏，让页面更像现代独立网站 */
[data-testid="stSidebar"], [data-testid="collapsedControl"] {
    display: none;
}

/* 主容器顶部留白收紧 */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
    max-width: 1440px;
}

/* 顶部蓝白黄 Hero 横幅 */
.hero-banner {
    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 65%, #3B82F6 100%);
    border-radius: 16px;
    padding: 1.15rem 1.5rem;
    color: #FFFFFF;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.16);
    border-bottom: 4px solid #FACC15;
    margin-bottom: 0.75rem;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: 0.3px;
    margin: 0;
    color: #FFFFFF;
}
.hero-sub {
    font-size: 0.88rem;
    color: #DBEAFE;
    margin-top: 0.3rem;
}
.status-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.65rem;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.68rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.16);
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.25);
}
.status-pill-yellow {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FACC15;
}

/* 卡片与指标美化 */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-top: 3px solid #FACC15;
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] {
    color: #1E40AF !important;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #0F172A !important;
    font-weight: 800;
}

/* 按钮蓝白黄风格 */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid #BFDBFE;
    background-color: #FFFFFF;
    color: #1E3A8A;
    transition: all 0.18s ease;
}
.stButton > button:hover {
    border-color: #2563EB;
    background-color: #EFF6FF;
    color: #1D4ED8;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FACC15 0%, #F59E0B 100%);
    color: #1E293B;
    border: none;
    box-shadow: 0 4px 12px rgba(245, 158, 11, 0.28);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #FDE047 0%, #F59E0B 100%);
    color: #0F172A;
}

/* 聊天气泡与面板边框 */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
    border-color: #DBEAFE !important;
    background-color: #FFFFFF;
}

/* Tabs 样式 */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #EFF6FF;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #1E40AF;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background-color: #FFFFFF !important;
    color: #1D4ED8 !important;
    box-shadow: 0 1px 4px rgba(37, 99, 235, 0.15);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CATEGORY_CN = {
    "lunch": "午餐聚餐",
    "dinner": "晚餐聚餐",
    "icebreak": "集体破冰",
    "entertainment": "室内娱乐",
    "outdoor": "户外景点",
    "leisure": "休闲看展",
}

# 蓝白黄和谐色板
CATEGORY_COLORS = {
    "lunch": "#F59E0B",        # 暖黄橙
    "dinner": "#D97706",       # 深琥珀黄
    "icebreak": "#2563EB",     # 学院主蓝
    "entertainment": "#1D4ED8",# 深海蓝
    "outdoor": "#0EA5E9",      # 天空蓝
    "leisure": "#FACC15",      # 明亮暖黄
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
                    "你好！我是 **班级团建 AI for OR 智能规划助手**。\n\n"
                    "你可以直接输入团建需求，或点击上方 **「快捷演示」** 按钮体验：\n"
                    "1. 多人群体偏好 + Max-Min 公平性精确求解（OR-Tools Group OPTW）\n"
                    "2. 预算/时间冲突时的 **弹性松弛无解诊断与折中协商**\n"
                    "3. 雨天/换城市/换出发点等 **What-If 动态重排** 与微信群通知生成\n\n"
                    "💡 需要填写自己的 API Key、切换城市或微调模型权重，点击右上角 **「⚙️ 设置」** 即可。"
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
        text_color = "#0F172A" if color in ("#FACC15", "#F59E0B") else "#FFFFFF"
        fig.add_trace(
            go.Bar(
                x=[(t_end - t_start).total_seconds() * 1000],
                y=[f"{s.order}. {s.venue_name}"],
                base=[t_start],
                orientation="h",
                marker_color=color,
                marker_line_color="#FFFFFF",
                marker_line_width=1.5,
                name=cat_label,
                text=f"{s.arrival_time}-{s.departure_time} | ¥{s.cost_per_person:.0f}",
                textposition="inside",
                insidetextfont=dict(color=text_color, size=12),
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
        title=dict(
            text=f"最优团建日程时间轴（{minutes_to_hhmm(start_min)} 从{depot_name}出发 → {res.return_to_depot_time} 返回）",
            font=dict(color="#1E3A8A", size=14),
        ),
        xaxis=dict(type="date", tickformat="%H:%M", title="时间", gridcolor="#EFF6FF"),
        yaxis=dict(autorange="reversed", title=""),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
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
    sizes = [17] + [14] * len(res.stops) + [12]
    colors = ["#F59E0B"] + [CATEGORY_COLORS.get(s.category, "#2563EB") for s in res.stops] + ["#F59E0B"]

    fig = go.Figure()
    fig.add_trace(
        go.Scattermapbox(
            lat=lats,
            lon=lngs,
            mode="lines",
            line=dict(width=3.5, color="#1D4ED8"),
            name="团建路线",
            hoverinfo="none",
        )
    )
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
        margin=dict(l=0, r=0, t=8, b=0),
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
                marker_color=["#1D4ED8", "#3B82F6", "#60A5FA"][: len(groups)],
                text=[f"{v:.1f}" for v in scores],
                textposition="outside",
            )
        ]
    )
    fig.add_hline(
        y=res.min_group_satisfaction,
        line_dash="dash",
        line_width=2.5,
        line_color="#F59E0B",
        annotation_text=f"Max-Min 公平底线 Z_min = {res.min_group_satisfaction:.1f}",
        annotation_position="top right",
        annotation_font_color="#B45309",
    )
    fig.update_layout(
        title=dict(text="各兴趣小组累计满意度对比", font=dict(color="#1E3A8A", size=14)),
        yaxis=dict(title="累计满意度得分", gridcolor="#EFF6FF"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def build_cost_pie(res: ItineraryResult) -> go.Figure:
    labels = [s.venue_name for s in res.stops] + ["全程交通均摊"]
    values = [s.cost_per_person for s in res.stops] + [res.total_transit_cost]
    pie_colors = ["#1E3A8A", "#2563EB", "#60A5FA", "#F59E0B", "#FACC15", "#93C5FD", "#FDE68A"]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                marker=dict(colors=pie_colors[: len(labels)], line=dict(color="#FFFFFF", width=2)),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=f"人均费用构成（合计 ¥{res.total_cost_per_person:.1f}）", font=dict(color="#1E3A8A", size=14)),
        paper_bgcolor="#FFFFFF",
        height=310,
        margin=dict(l=10, r=10, t=45, b=10),
    )
    return fig


def send_user_message(text: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": text})
    with st.spinner("Agent 正在解析需求并调用 OR-Tools 求解..."):
        reply = st.session_state.agent.chat(text)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


# ---------------- 设置弹窗（收敛 API 配置、城市出发点与模型参数） ----------------
@st.dialog("⚙️ 系统设置（API · 城市 · 模型参数）", width="large")
def open_settings_dialog() -> None:
    agent: TeamBuildingAgent = st.session_state.agent
    session: PlanningSession = agent.session
    req = session.request

    tab_api, tab_loc, tab_param = st.tabs(["🔑 API 密钥配置", "📍 城市与出发点", "🎛️ 模型参数微调"])

    with tab_api:
        st.caption("访客自带密钥模式（BYOK）：密钥仅保存在当前浏览器会话内存，不落盘、不共享。留空即可直接体验离线 OR-Tools 演示。")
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
            if st.button("✅ 保存并应用 API", type="primary", use_container_width=True):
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
            if st.button("🗑️ 清空自定义密钥", use_container_width=True):
                for k in ("custom_llm_key", "custom_amap_key", "custom_base_url", "custom_model"):
                    st.session_state.pop(k, None)
                session.amap = AmapService(api_key=settings.amap_api_key, use_live_api=bool(settings.amap_api_key))
                st.session_state.agent = TeamBuildingAgent(session=session)
                st.rerun()

    with tab_loc:
        st.caption("支持全国任意城市。切换至深圳市以外的城市且已配置高德 Key 时，系统会自动拉取当地 6 大品类真实团建候选点。")
        input_city = st.text_input("团建城市", value=req.city, placeholder="如：深圳市、北京市、上海市、杭州市")
        input_depot = st.text_input("集合出发点", value=req.depot.name, placeholder="如：清华大学深圳国际研究生院")
        if st.button("📍 更新城市与出发点", type="primary", use_container_width=True):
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
                st.session_state.last_toast = note
            st.rerun()

    with tab_param:
        c1, c2 = st.columns(2)
        with c1:
            num_students = st.slider("参与人数 N", 10, 80, int(req.num_students), step=5)
            budget = st.slider("人均预算 B（元）", 60, 350, int(req.budget_per_person), step=10)
            weather = st.radio(
                "天气状况",
                options=["sunny", "rainy"],
                format_func=lambda x: "☀️ 晴天（室内外皆可）" if x == "sunny" else "🌧️ 雨天（禁用室外）",
                index=0 if req.weather == "sunny" else 1,
            )
        with c2:
            beta_fair = st.slider("公平性权重 β (Max-Min)", 0.0, 3.0, float(req.weights.beta), step=0.2)
            delta_cost = st.slider("省钱权重 δ", 0.0, 0.2, float(req.weights.delta), step=0.01)
            max_transit = st.slider("最大总通勤时间（分钟）", 60, 240, int(req.max_transit_min), step=15)

        if st.button("⚙️ 应用参数并立即求解", type="primary", use_container_width=True):
            execute_tool(
                session,
                "update_planning_constraints",
                {
                    "num_students": num_students,
                    "budget_per_person": float(budget),
                    "weather": weather,
                    "beta": beta_fair,
                    "delta": delta_cost,
                    "max_transit_min": max_transit,
                },
            )
            execute_tool(session, "run_itinerary_optimizer", {})
            st.rerun()


# ---------------- 页面主流程 ----------------
init_state()
agent: TeamBuildingAgent = st.session_state.agent
session: PlanningSession = agent.session
req = session.request

if st.session_state.get("last_toast"):
    st.toast(st.session_state.pop("last_toast"), icon="📍")

# 顶部蓝白黄 Hero 横幅 + 右上角设置按钮
hdr_left, hdr_right = st.columns([5.8, 1.2], vertical_alignment="center")
with hdr_left:
    llm_badge = f"🤖 LLM：{agent.model}" if agent.is_live_llm else "🤖 离线演示模式"
    amap_badge = "🗺 高德实时 API" if session.amap.use_live_api else "🗺 离线估算"
    weather_badge = "☀️ 晴天" if req.weather == "sunny" else "🌧️ 雨天(仅室内)"
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🧭 班级团建行程规划 AI for OR Agent</div>
            <div class="hero-sub">神经符号运筹优化助手 · DeepSeek Function Calling × 高德地图 × Google OR-Tools MILP</div>
            <div class="status-row">
                <span class="status-pill status-pill-yellow">📍 {req.city} · {req.depot.name}</span>
                <span class="status-pill">👥 {req.num_students}人 · 预算 ¥{req.budget_per_person:.0f}</span>
                <span class="status-pill">{weather_badge}</span>
                <span class="status-pill">{llm_badge}</span>
                <span class="status-pill">{amap_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    if st.button("⚙️ 设置", type="primary", use_container_width=True, help="配置 API Key、切换城市出发点与微调运筹参数"):
        open_settings_dialog()
    if st.button("🔄 立即求解", use_container_width=True, help="按当前参数直接运行 OR-Tools"):
        execute_tool(session, "run_itinerary_optimizer", {})
        st.rerun()

# 快捷演示胶囊栏（替代侧边栏的答辩三幕剧）
d1, d2, d3 = st.columns(3, gap="small")
with d1:
    if st.button("🎬 第一幕：初始群聊生成最优方案", use_container_width=True):
        send_user_message(
            f"全班35人，本周六9点在{req.depot.name}出发，晚上8点前回校，人均预算160元以内，兼顾硬核密室派、拍照派和躺平派，帮我们规划最优团建行程！"
        )
        st.rerun()
with d2:
    if st.button("⚠️ 第二幕：90元预算冲突无解协商", use_container_width=True):
        send_user_message("班费紧张，人均预算砍到90元，但海岸城烤肉和超级密室逃脱一个都不能少！")
        st.rerun()
with d3:
    if st.button("🌧️ 第三幕：突发大雨重排 + 群通知", use_container_width=True):
        if session.request.budget_per_person < 120:
            execute_tool(
                session,
                "update_planning_constraints",
                {"budget_per_person": 160.0, "must_visit_ids": []},
            )
        send_user_message("坏了，天气预报周六下午有暴雨，取消所有室外活动重新规划，并生成一版可直接发班级微信群的团建通知！")
        st.rerun()

st.write("")

# ---------------- 主体双栏布局 ----------------
left_col, right_col = st.columns([1.0, 1.4], gap="large")

with left_col:
    st.markdown("#### 💬 Agent 交互对话")
    chat_box = st.container(height=530, border=True)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_prompt = st.chat_input("输入团建需求、随机地名、What-If 追问或采纳折中方案...")
    if user_prompt:
        send_user_message(user_prompt)
        st.rerun()

    if session.tool_logs:
        with st.expander(f"🔍 查看最近工具调用记录（共 {len(session.tool_logs)} 次）", expanded=False):
            for log in reversed(session.tool_logs[-6:]):
                st.markdown(f"**Tool**: `{log['tool']}`")
                st.code(json.dumps(log["args"], ensure_ascii=False, indent=2), language="json")

with right_col:
    st.markdown("#### 📊 运筹优化决策看板")
    res = session.last_result
    inf = session.last_infeasibility

    if res is None:
        with st.container(border=True):
            st.info(
                "👈 点击上方 **「第一幕：初始群聊生成最优方案」** 或右上角 **「🔄 立即求解」**，即可查看 OR-Tools 精确求解的时间轴、路线图与公平性分析。"
            )
    elif res.status in ("OPTIMAL", "FEASIBLE"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "人均总花费",
            f"¥{res.total_cost_per_person:.1f}",
            f"预算 ¥{req.budget_per_person:.0f}",
        )
        m2.metric("加权总满意度", f"{res.weighted_satisfaction:.1f}")
        m3.metric("最弱小组 Z_min", f"{res.min_group_satisfaction:.1f}")
        m4.metric(
            "总通勤 / 求解耗时",
            f"{res.total_transit_min:.0f} min",
            f"{res.solve_time_sec:.3f}s ({res.solver_name})",
        )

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
                if st.button("一键生成微信群团建通知", type="primary"):
                    execute_tool(session, "generate_wechat_notice", {})
                    st.rerun()
            if session.last_notice:
                st.code(session.last_notice, language="text")
    else:
        st.error("⚠️ 当前约束组合在 OR-Tools 中无可行解（INFEASIBLE）")
        if inf:
            st.warning(inf.summary)
            st.markdown("##### 🩺 弹性松弛诊断推荐的折中方案")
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
                        if st.button(f"✅ 采纳{opt.option_name[:4]}", type="primary", key=f"adopt_{idx}"):
                            if opt.budget_slack > 0:
                                req.budget_per_person += opt.budget_slack
                            if opt.dropped_must_visit:
                                req.must_visit_ids = []
                            session.last_result = opt.itinerary
                            session.last_infeasibility = None
                            st.rerun()
