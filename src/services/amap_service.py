"""高德地图 Web 服务封装 + 本地缓存 + 离线兜底估算。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from src.config import settings
from src.models.schemas import Location, Venue


CATEGORY_BASE_SCORES: Dict[str, Dict[str, float]] = {
    "lunch": {"硬核团建派": 8.4, "拍照逛吃派": 8.5, "休闲躺平派": 8.2},
    "dinner": {"硬核团建派": 8.2, "拍照逛吃派": 8.8, "休闲躺平派": 8.5},
    "icebreak": {"硬核团建派": 8.8, "拍照逛吃派": 7.8, "休闲躺平派": 9.2},
    "entertainment": {"硬核团建派": 9.5, "拍照逛吃派": 7.4, "休闲躺平派": 7.0},
    "outdoor": {"硬核团建派": 7.0, "拍照逛吃派": 9.5, "休闲躺平派": 8.2},
    "leisure": {"硬核团建派": 6.5, "拍照逛吃派": 9.3, "休闲躺平派": 9.0},
}


def compute_amap_group_scores(
    category: str,
    rating_raw: object,
    group_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """按「品类基础偏好分 + 高德商家评分加成」生成各小组满意度评分（4.0~10.0）。"""
    groups = group_names or ["硬核团建派", "拍照逛吃派", "休闲躺平派"]
    base_scores = CATEGORY_BASE_SCORES.get(category, {})
    try:
        rating_val = float(rating_raw) if rating_raw not in (None, "", "[]") else 4.3
    except (ValueError, TypeError):
        rating_val = 4.3
    bonus = max(-0.8, min(0.8, (rating_val - 4.3) * 1.2))
    return {
        g: round(max(4.0, min(10.0, base_scores.get(g, 8.0) + bonus)), 1)
        for g in groups
    }


def load_sample_venues(path: Optional[Path] = None) -> List[Venue]:
    """加载本地深圳团建候选地点库。"""
    target = path or settings.sample_venues_path
    with open(target, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Venue(**item) for item in raw]


def haversine_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    """计算两点间的球面直线距离（公里）。"""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def estimate_transit_cost_per_person(distance_km: float, num_students: int) -> float:
    """根据距离与人数估算深圳人均交通费（元）。

    - <= 1.2 km：默认步行，费用 0 元
    - > 1.2 km：按 4 人拼打车（起步 12 元/3km，超出 2.8 元/km）或大巴均摊估算
    """
    if distance_km <= 1.2:
        return 0.0
    if num_students >= 25:
        # 大巴/拼车混合均摊：短途较便宜，长途线性增长
        return round(max(3.0, 2.0 + distance_km * 0.75), 1)
    taxi_total = 12.0 + max(0.0, distance_km - 3.0) * 2.8
    return round(taxi_total / 4.0, 1)


class AmapService:
    """高德地图 Web 服务客户端（支持本地持久化缓存与无 Key 离线降级）。"""

    BASE_URL = "https://restapi.amap.com/v3"

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_path: Optional[Path] = None,
        use_live_api: bool = True,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.amap_api_key).strip()
        self.cache_path = cache_path or settings.amap_cache_path
        self.use_live_api = use_live_api and bool(self.api_key)
        self._cache: Dict[str, dict] = self._load_cache()

    def _load_cache(self) -> Dict[str, dict]:
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {"geocode": {}, "distance": {}}
        return {"geocode": {}, "distance": {}}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)

    def geocode(self, address: str, city: Optional[str] = None) -> Location:
        """地理编码：将地名/学校名称解析为高德 GCJ-02 经纬度。"""
        city = city or settings.default_city
        cache_key = f"{city}|{address}"
        if cache_key in self._cache.get("geocode", {}):
            return Location(**self._cache["geocode"][cache_key])

        if self.use_live_api:
            try:
                resp = requests.get(
                    f"{self.BASE_URL}/geocode/geo",
                    params={"key": self.api_key, "address": address, "city": city},
                    timeout=6,
                )
                data = resp.json()
                if data.get("status") == "1" and data.get("geocodes"):
                    geo = data["geocodes"][0]
                    loc_str = geo.get("location", "")
                    if isinstance(loc_str, str) and "," in loc_str:
                        lng_str, lat_str = loc_str.split(",")
                        loc = Location(
                            name=address,
                            lng=float(lng_str),
                            lat=float(lat_str),
                            address=geo.get("formatted_address", address),
                        )
                        self._cache.setdefault("geocode", {})[cache_key] = loc.model_dump()
                        self._save_cache()
                        return loc
            except Exception:
                pass

            # 地标/商圈简称在 geocode/geo 可能搜不到，自动用 place/text 兜底
            try:
                pois = self.search_pois(address, city=city, limit=1)
                if pois and pois[0].get("source") == "amap_live":
                    p = pois[0]
                    loc = Location(
                        name=p.get("name") or address,
                        lng=float(p["lng"]),
                        lat=float(p["lat"]),
                        address=str(p.get("address") or address),
                    )
                    self._cache.setdefault("geocode", {})[cache_key] = loc.model_dump()
                    self._save_cache()
                    return loc
            except Exception:
                pass

        # 离线兜底：默认返回清华大学深圳国际研究生院坐标
        return Location(
            name=address,
            lng=settings.default_depot_lng,
            lat=settings.default_depot_lat,
            address=f"{city}{address}（离线默认坐标）",
        )

    def search_pois(
        self,
        keywords: str,
        city: Optional[str] = None,
        limit: int = 5,
    ) -> List[dict]:
        """调用高德 POI 关键词搜索补充真实商家；离线时返回本地库匹配结果。"""
        city = city or settings.default_city
        if self.use_live_api:
            try:
                resp = requests.get(
                    f"{self.BASE_URL}/place/text",
                    params={
                        "key": self.api_key,
                        "keywords": keywords,
                        "city": city,
                        "citylimit": "true",
                        "offset": limit,
                        "extensions": "all",
                    },
                    timeout=6,
                )
                data = resp.json()
                if data.get("status") == "1" and data.get("pois"):
                    results = []
                    for p in data["pois"][:limit]:
                        loc_str = p.get("location", "")
                        if not isinstance(loc_str, str) or "," not in loc_str:
                            continue
                        lng_str, lat_str = loc_str.split(",")
                        biz = p.get("biz_ext") or {}
                        cost_raw = biz.get("cost")
                        try:
                            cost = float(cost_raw) if cost_raw and str(cost_raw) != "[]" else 60.0
                        except ValueError:
                            cost = 60.0
                        results.append(
                            {
                                "name": p.get("name", ""),
                                "address": p.get("address", ""),
                                "lng": float(lng_str),
                                "lat": float(lat_str),
                                "type": p.get("type", ""),
                                "cost_per_person": cost,
                                "rating": biz.get("rating", ""),
                                "source": "amap_live",
                            }
                        )
                    return results
            except Exception:
                pass

        # 离线兜底：从本地样本库按关键词检索
        venues = load_sample_venues()
        matched = [
            {
                "id": v.id,
                "name": v.name,
                "address": v.address,
                "lng": v.lng,
                "lat": v.lat,
                "category": v.category,
                "cost_per_person": v.cost_per_person,
                "source": "local_sample",
            }
            for v in venues
            if keywords in v.name
            or keywords in v.description
            or any(keywords in t for t in v.tags)
        ]
        return matched[:limit]

    def _estimate_pair_offline(self, loc1: Location, loc2: Location) -> Tuple[float, float]:
        """离线估算两地驾车距离（km）与耗时（分钟）。"""
        straight_km = haversine_km(loc1.lng, loc1.lat, loc2.lng, loc2.lat)
        if straight_km < 0.05:
            return 0.0, 0.0
        # 深圳南山区路网绕行系数约 1.35，平均车速约 28 km/h，加 6 分钟上下车/等红灯缓冲
        road_km = straight_km * 1.35
        if road_km <= 1.2:
            # 步行约 4.5 km/h
            duration_min = max(5.0, (road_km / 4.5) * 60.0)
        else:
            duration_min = max(8.0, (road_km / 28.0) * 60.0 + 6.0)
        return round(road_km, 2), round(duration_min, 1)

    def get_distance_matrix(
        self,
        locations: List[Location],
        num_students: int = 35,
    ) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float], str]:
        """获取节点两两之间的 (通行时间矩阵 分钟, 人均交通费矩阵 元, 数据来源)。

        使用高德 v3/distance 批量接口（每次最多 100 个起点对 1 个终点），并持久化缓存。
        """
        n = len(locations)
        time_matrix: Dict[Tuple[int, int], float] = {}
        cost_matrix: Dict[Tuple[int, int], float] = {}
        dist_cache = self._cache.setdefault("distance", {})
        used_live = False
        cache_dirty = False

        # 先尝试查缓存，收集缺失的点对
        missing_by_dest: Dict[int, List[int]] = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    time_matrix[(i, j)] = 0.0
                    cost_matrix[(i, j)] = 0.0
                    continue
                key = (
                    f"{locations[i].lng:.4f},{locations[i].lat:.4f}->"
                    f"{locations[j].lng:.4f},{locations[j].lat:.4f}"
                )
                if key in dist_cache:
                    road_km = dist_cache[key]["km"]
                    dur_min = dist_cache[key]["min"]
                    time_matrix[(i, j)] = dur_min
                    cost_matrix[(i, j)] = estimate_transit_cost_per_person(road_km, num_students)
                else:
                    missing_by_dest.setdefault(j, []).append(i)

        # 对缺失的点对，如配置了高德 Key 则批量请求 v3/distance
        if self.use_live_api and missing_by_dest:
            for dest_idx, origin_indices in missing_by_dest.items():
                dest_loc = locations[dest_idx]
                dest_str = f"{dest_loc.lng:.6f},{dest_loc.lat:.6f}"
                # 每次最多 100 个起点
                for start in range(0, len(origin_indices), 100):
                    batch = origin_indices[start : start + 100]
                    origins_str = "|".join(
                        f"{locations[o].lng:.6f},{locations[o].lat:.6f}" for o in batch
                    )
                    try:
                        resp = requests.get(
                            f"{self.BASE_URL}/distance",
                            params={
                                "key": self.api_key,
                                "origins": origins_str,
                                "destination": dest_str,
                                "type": 1,  # 1 = 驾车导航距离与时间
                            },
                            timeout=8,
                        )
                        data = resp.json()
                        if data.get("status") == "1" and data.get("results"):
                            used_live = True
                            for item in data["results"]:
                                o_pos = int(item["origin_id"]) - 1
                                o_idx = batch[o_pos]
                                road_km = round(float(item["distance"]) / 1000.0, 2)
                                dur_min = round(max(5.0, float(item["duration"]) / 60.0), 1)
                                key = (
                                    f"{locations[o_idx].lng:.4f},{locations[o_idx].lat:.4f}->"
                                    f"{dest_loc.lng:.4f},{dest_loc.lat:.4f}"
                                )
                                dist_cache[key] = {"km": road_km, "min": dur_min}
                                cache_dirty = True
                                time_matrix[(o_idx, dest_idx)] = dur_min
                                cost_matrix[(o_idx, dest_idx)] = estimate_transit_cost_per_person(
                                    road_km, num_students
                                )
                    except Exception:
                        break

        if cache_dirty:
            self._save_cache()

        # 其余未命中的点对使用离线 Haversine 估算填充
        for i in range(n):
            for j in range(n):
                if (i, j) not in time_matrix:
                    road_km, dur_min = self._estimate_pair_offline(locations[i], locations[j])
                    time_matrix[(i, j)] = dur_min
                    cost_matrix[(i, j)] = estimate_transit_cost_per_person(road_km, num_students)

        source = "amap_live" if used_live else ("amap_cache_or_offline" if dist_cache else "offline_haversine")
        return time_matrix, cost_matrix, source

    def build_city_venues(
        self,
        city: str,
        group_names: Optional[List[str]] = None,
        target_area: str = "",
    ) -> List[Venue]:
        """利用高德 POI 搜索为任意城市或指定片区动态构建 6 大品类的团建候选地点池。"""
        if not self.use_live_api:
            return []

        groups = group_names or ["硬核团建派", "拍照逛吃派", "休闲躺平派"]
        area_prefix = f"{target_area.strip()} " if target_area and target_area.strip() else ""
        # (品类, 搜索关键词, 室内外, 默认费用, 时长, 开门, 最晚到达, 三派基础偏好)
        specs = [
            ("lunch", f"{area_prefix}烤肉 火锅 聚餐餐厅", False, 78.0, 80, 660, 810, {"硬核团建派": 8.4, "拍照逛吃派": 8.5, "休闲躺平派": 8.2}),
            ("dinner", f"{area_prefix}特色餐厅 聚餐晚宴", False, 88.0, 85, 1020, 1140, {"硬核团建派": 8.2, "拍照逛吃派": 8.8, "休闲躺平派": 8.5}),
            ("icebreak", f"{area_prefix}轰趴馆 桌游团建", False, 50.0, 110, 540, 1080, {"硬核团建派": 8.8, "拍照逛吃派": 7.8, "休闲躺平派": 9.2}),
            ("entertainment", f"{area_prefix}密室逃脱 卡丁车 KTV", False, 68.0, 100, 600, 1080, {"硬核团建派": 9.5, "拍照逛吃派": 7.4, "休闲躺平派": 7.0}),
            ("outdoor", f"{area_prefix}公园 风景名胜 文化街区", True, 15.0, 95, 540, 1050, {"硬核团建派": 7.0, "拍照逛吃派": 9.5, "休闲躺平派": 8.2}),
            ("leisure", f"{area_prefix}美术馆 博物馆 商业广场", False, 30.0, 90, 570, 1050, {"硬核团建派": 6.5, "拍照逛吃派": 9.3, "休闲躺平派": 9.0}),
        ]

        venues: List[Venue] = []
        seen_names = set()
        idx_counter = 0

        for cat, kw, is_outdoor, default_cost, dur, open_m, close_m, base_scores in specs:
            pois = self.search_pois(kw, city=city, limit=4)
            added = 0
            for p in pois:
                if p.get("source") != "amap_live":
                    continue
                name = str(p.get("name", "")).strip()
                if not name or name in seen_names:
                    continue
                seen_names.add(name)
                idx_counter += 1
                added += 1

                # 结合高德商家评分做差异化加成
                try:
                    rating_val = float(p.get("rating") or 4.3)
                except ValueError:
                    rating_val = 4.3
                scores = compute_amap_group_scores(cat, rating_val, groups)
                cost = float(p.get("cost_per_person") or default_cost)
                if cat == "outdoor" and cost > 50:
                    cost = default_cost

                venues.append(
                    Venue(
                        id=f"C{idx_counter}",
                        name=name,
                        category=cat,  # type: ignore[arg-type]
                        is_outdoor=is_outdoor,
                        lng=float(p["lng"]),
                        lat=float(p["lat"]),
                        address=str(p.get("address") or city),
                        capacity=80,
                        cost_per_person=round(cost, 1),
                        duration_min=dur,
                        open_time_min=open_m,
                        close_time_min=close_m,
                        group_scores=scores,
                        tags=[city, cat, "高德实时构建"],
                        description=f"{city}高德实时检索地点（评分 {rating_val:.1f}）",
                    )
                )
                if added >= 3:
                    break

        return venues
