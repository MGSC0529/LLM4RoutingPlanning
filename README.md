# 班级团建行程规划 AI for OR Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB?style=flat-square)](https://www.python.org/)
[![OR-Tools](https://img.shields.io/badge/Solver-Google%20OR--Tools-1E3A8A?style=flat-square)](https://developers.google.com/optimization)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-F59E0B?style=flat-square)](https://streamlit.io/)

一个将 **大语言模型（LLM Function Calling）**、**高德地图实时路网** 与 **Google OR-Tools 混合整数线性规划（MILP）** 闭环结合的 **AI for Operations Research** 智能决策助手。

只需用自然语言描述班级团建需求（人数、预算、时间窗、多群体偏好、必去地点或突发雨天），系统即可在秒级求出兼顾**全班总满意度、少数派公平性、预算与通勤效率**的全局最优行程，并在需求冲突无解时自动给出量化折中方案。

---

## 核心特性

- **群体公平定向模型（Group OPTW）**
  - 综合约束：开放时间窗、人均总预算、总通勤上限、场地人数容量、餐饮/破冰品类要求、雨天室外禁用、互斥与先后顺序。
  - 公平性保障：支持**任意数量自定义兴趣小组**（未指定比例时默认均分 $1/K$），通过线性化 **Max-Min 公平指标 $Z_{\min}$** 保护最不满意群体的体验。
- **无解急诊与折中协商（Elastic Relaxation）**
  - 当用户输入矛盾条件导致 `INFEASIBLE`（例如预算极低却指定多个高消费必去点）时，自动触发弹性松弛模型，精准计算预算/时间缺口，并生成多套可执行的折中替代方案。
- **全国城市与随机地名实时扩展**
  - 接入高德地图 Web 服务 API，支持自由切换全国任意城市与出发点；遇到预设库外的随机地名时自动检索并动态加入求解器候选池。
- **隐私安全的自带密钥模式（BYOK）**
  - 访客可在网页右上角 **「设置」** 中填入自己的 DeepSeek / OpenAI 兼容 API Key 与高德 Key（仅存于当前浏览器会话内存，不落盘、不共享）；不填 Key 亦可直接免费体验离线 OR-Tools 精确求解演示。

---

## 系统架构

采用 **神经符号混合架构（Neuro-Symbolic / Tool-Augmented OR）**：LLM 负责模糊语义解析、实体对齐与多轮协商，OR-Tools 负责严谨的数学规划求解，彻底杜绝大模型直接算账/排时间窗的幻觉问题。

```mermaid
flowchart LR
    U["用户自然语言需求<br/>(群聊 / What-If 追问)"] <--> A["LLM Agent 编排层<br/>(OpenAI SDK Function Calling)"]
    A --> T1["高德地图服务<br/>(地理编码 / POI动态入池 / 距离矩阵)"]
    A --> T2["OR-Tools MILP 引擎<br/>(Group OPTW + 弹性松弛诊断)"]
    T1 --> T2
    T2 --> V["极简可视化决策看板<br/>(甘特时间轴 / 路线地图 / 公平性与预算 / 群通知)"]
```

---

## 运筹学模型速览

将集合出发点拆分为虚拟起点 $0$ 与终点 $n+1$，对候选地点 $P = \{1,\dots,n\}$ 定义边变量 $x_{ij}\in\{0,1\}$、访问变量 $y_i\in\{0,1\}$、到达时刻 $a_i\ge 0$ 与公平底线 $Z_{\min}\ge 0$：

- **多目标函数**：
  $$\max \quad \alpha \sum_{g \in G} w_g \sum_{i \in P} s_{g,i} y_i \;+\; \beta \, Z_{\min} \;-\; \gamma \sum_{(i,j)} t_{ij} x_{ij} \;-\; \delta \left(\sum_{i} c_i y_i + \sum_{(i,j)} f_{ij} x_{ij}\right)$$
- **紧致 Big-M 时间衔接（自动消除子回路）**：
  $$a_i + d_i + t_{ij} - M_{ij}(1 - x_{ij}) \le a_j, \qquad M_{ij} = \max(0,\; l_i + d_i + t_{ij} - e_j)$$
- **Max-Min 公平性线性化**：
  $$Z_{\min} \le \sum_{i \in P} s_{g,i} y_i, \qquad \forall g \in G$$
- **无解弹性恢复**：引入非负松弛变量 $(s_B, s_T, s_{\text{tr}}, s_i^{\text{must}}, s_c^{\text{cat}})$ 最小化加权违约代价，并按「保活动放预算」与「守预算换活动」双策略重算折中方案。

---

## 快速上手

### 方式一：在线体验
打开部署后的 Web 页面后：
1. 点击右上角 **「示例」** 可一键体验三大典型场景（正常多群体规划、低预算无解协商、突发雨天重排与群通知生成）。
2. 如需使用自然语言自由对话或切换全国其他城市，点击右上角 **「设置」** 填入你自己的 LLM API Key 与高德 Web 服务 Key 即可。

### 方式二：本地运行

```bash
# 1. 克隆仓库
git clone https://github.com/MGSC0529/LLM4RoutingPlanning.git
cd LLM4RoutingPlanning

# 2. 安装依赖
pip install -r requirements.txt

# 3. （可选）配置本地环境变量
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY 与 AMAP_API_KEY；也可留空，启动后在网页右上角「设置」中填写

# 4. 启动应用
streamlit run app.py
```

---

## 目录结构

```text
├── app.py                        # Streamlit 极简蓝白黄前端交互界面
├── .streamlit/config.toml        # 前端主题配置
├── data/sample_venues.json       # 内置深圳 22 个团建候选地点库
├── src/
│   ├── config.py                 # 环境变量与 st.secrets 配置读取
│   ├── models/schemas.py         # Pydantic v2 数据契约
│   ├── services/amap_service.py  # 高德地理编码、POI 搜索、批量距离矩阵与本地缓存
│   ├── solver/optw_solver.py     # OR-Tools Group OPTW 求解器与弹性松弛诊断引擎
│   └── agent/
│       ├── tools.py              # Function Calling 工具箱与会话状态管理
│       └── orchestrator.py       # DeepSeek / OpenAI 兼容多轮工具调用编排器
├── scripts/run_benchmark.py      # 预算敏感性与效率-公平 Pareto 基准实验脚本
└── tests/                        # 求解器、地图服务与 Agent 端到端单元测试
```

---

## 测试与基准实验

```bash
# 运行全部 9 项自动化单元测试
python -m pytest -v

# 运行预算敏感性（晴/雨）与公平性 Pareto 权衡实验（图表输出至 outputs/）
python scripts/run_benchmark.py
```
