"""全局配置管理：优先读取环境变量 / .env，其次兼容 Streamlit Community Cloud 的 st.secrets。"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# 加载本地 .env（云端部署时不存在也没关系）
load_dotenv(ROOT_DIR / ".env")


def _get_secret(key: str, default: str = "") -> str:
    """按 环境变量 -> Streamlit st.secrets -> 默认值 的顺序读取配置。"""
    val = os.getenv(key)
    if val is not None and str(val).strip():
        return str(val).strip()
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


class Settings:
    """运行期配置读取器（动态读取环境变量与 st.secrets，方便本地测试与云端部署）。"""

    @property
    def deepseek_api_key(self) -> str:
        val = _get_secret("DEEPSEEK_API_KEY", "")
        return "" if val == "your_deepseek_api_key_here" else val

    @property
    def deepseek_base_url(self) -> str:
        return _get_secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    @property
    def deepseek_model(self) -> str:
        return _get_secret("DEEPSEEK_MODEL", "deepseek-chat")

    @property
    def amap_api_key(self) -> str:
        val = _get_secret("AMAP_API_KEY", "")
        return "" if val == "your_amap_web_service_key_here" else val

    @property
    def default_city(self) -> str:
        return _get_secret("DEFAULT_CITY", "深圳市")

    @property
    def default_depot_name(self) -> str:
        return _get_secret("DEFAULT_DEPOT_NAME", "清华大学深圳国际研究生院")

    @property
    def default_depot_lng(self) -> float:
        return float(_get_secret("DEFAULT_DEPOT_LNG", "113.9685"))

    @property
    def default_depot_lat(self) -> float:
        return float(_get_secret("DEFAULT_DEPOT_LAT", "22.5920"))

    @property
    def sample_venues_path(self) -> Path:
        return DATA_DIR / "sample_venues.json"

    @property
    def amap_cache_path(self) -> Path:
        return DATA_DIR / "amap_cache.json"


settings = Settings()
