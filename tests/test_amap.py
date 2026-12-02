"""高德地图服务与深圳样本数据单元测试。"""

from src.models.schemas import Location
from src.services.amap_service import AmapService, load_sample_venues


def test_load_sample_venues():
    venues = load_sample_venues()
    assert len(venues) >= 20
    categories = {v.category for v in venues}
    assert {"lunch", "dinner", "icebreak", "entertainment", "outdoor", "leisure"}.issubset(categories)
    # 检查每个地点时间窗合法
    for v in venues:
        assert v.open_time_min <= v.close_time_min
        assert v.capacity >= 30


def test_offline_distance_matrix(tmp_path):
    service = AmapService(api_key="", cache_path=tmp_path / "cache.json", use_live_api=False)
    depot = Location(name="清华大学深圳国际研究生院", lng=113.9685, lat=22.5920)
    venues = load_sample_venues()[:5]
    locs = [depot] + [Location(name=v.name, lng=v.lng, lat=v.lat) for v in venues]

    time_mat, cost_mat, source = service.get_distance_matrix(locs, num_students=35)
    assert source == "offline_haversine"
    for i in range(len(locs)):
        assert time_mat[(i, i)] == 0.0
        assert cost_mat[(i, i)] == 0.0
        for j in range(len(locs)):
            if i != j:
                assert time_mat[(i, j)] > 0
                assert cost_mat[(i, j)] >= 0
