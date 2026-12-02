# 班级团建行程规划 AI for OR Agent（清华大学深圳国际研究生院）

将 **DeepSeek 大模型（Function Calling）**、**高德地图 Web 服务 API** 与 **Google OR-Tools 混合整数线性规划（MILP）** 闭环结合的班级团建智能决策助手。

## 核心特性
- **群体公平定向模型（Group OPTW）**：综合考虑时间窗、人均预算、总通勤上限、场地人数容量、餐饮/破冰品类要求与 **Max-Min 公平性**（兼顾少数派兴趣小组）。
- **无解急诊与折中协商**：当需求冲突导致 `INFEASIBLE` 时，自动调用**弹性松弛模型**量化预算/时间缺口，生成多套可执行折中方案。
- **What-If 动态重排**：支持雨天一键禁用室外活动、增减预算、切换权重，并一键生成班级微信群通知。
- **高德实时接入 + 离线兜底**：支持高德地理编码、POI 搜索与批量路径耗时矩阵（自动缓存至 `data/amap_cache.json`），未填 API Key 时自动启用本地演示模式。

## 快速开始

### 1. 配置环境变量
复制 `.env.example` 为 `.env` 并填入你的 API Key：
```powershell
Copy-Item .env.example .env
```
编辑 `.env`：
```env
DEEPSEEK_API_KEY=你的DeepSeek_API_Key
AMAP_API_KEY=你的高德Web服务_API_Key
```
> 提示：即使暂未填写 API Key，也可直接启动前端体验离线演示模式 + 完整 OR-Tools 求解闭环。

### 2. 启动可视化交互看板
```powershell
streamlit run app.py
```

### 3. 运行测试与课程报告基准实验
```powershell
python -m pytest -v
python scripts/run_benchmark.py
```
基准实验会在 `outputs/` 目录生成预算敏感性 CSV/HTML 图表与效率-公平 Pareto 权衡曲线，可直接用于运筹学课程报告。

## 一键部署到公网（Streamlit Community Cloud）
1. 将本仓库推送到 GitHub（`.env` 已在 `.gitignore` 中忽略，不会上传密钥）。
2. 访问 [share.streamlit.io](https://share.streamlit.io/) 登录 GitHub，点击 **Create app** → 选择本仓库、分支 `main`、主入口文件 `app.py`。
3. 在 **Advanced settings → Secrets** 中粘贴以下 TOML 配置并填入真实密钥：
```toml
DEEPSEEK_API_KEY = "你的DeepSeek_API_Key"
DEEPSEEK_BASE_URL = "https://llmapi.paratera.com/v1"
DEEPSEEK_MODEL = "DeepSeek-V4.1-Flash"
AMAP_API_KEY = "你的高德Web服务_API_Key"
DEFAULT_CITY = "深圳市"
DEFAULT_DEPOT_NAME = "清华大学深圳国际研究生院"
DEFAULT_DEPOT_LNG = "113.9685"
DEFAULT_DEPOT_LAT = "22.5920"
```
4. 点击 **Deploy**，约 1–2 分钟即可获得公网访问链接！
