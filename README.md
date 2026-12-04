# HF-EVRP-PC-L — Движок маршрутизации разнородного парка грузовых БПЛА (Якутия / AirBridge Ops)

Техническая документация алгоритмического ядра **`HF-EVRP-PC-L`** (*Heterogeneous Fleet Electric Vehicle Routing Problem with Partial Recharging, Prize-Collecting and Load/Weather-Dependent Energy*) для хакатон-кейса «ЭРА-ГЛОНАСС: регулярная дрон-логистика на Дальнем Востоке и в Арктике (пилот Якутия)».

---

## 1. Быстрый старт

### Требования и установка окружения
Проект рассчитан на **Python 3.11+** (в текущем окружении используется `.venv` на **Python 3.13** и менеджер `uv`). Зависимости описаны в `pyproject.toml`: `numpy`, `pandas`, `matplotlib`, `plotly`, `pytest`.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python numpy pandas matplotlib plotly pytest
```

### Основные команды
```bash
# 1. Прогон всех 12 юнит-тестов
.venv/bin/pytest -v tests/test_solver.py

# 2. Полный бенчмарк (4 решателя, Optimality Gap, Ablation, Sensitivity + JSON/MD/PNG/HTML)
.venv/bin/python -m uav_routing.benchmark
```

### Минимальный пример вызова из кода / веб-бэкенда
```python
from uav_routing import ALNSSolver, GeoCache, generate_yakutia_instance

# 1. Собираем инстанс (или подставляем свой ProblemInstance из CSV/API)
instance = generate_yakutia_instance(
    seed=42,
    season_mode="offseason_ice_drift",  # "summer" | "offseason_ice_drift" | "winter_cold"
    num_chargers=3,                      # 0..5 включённых станций
)

# 2. Предрасчитываем матрицу расстояний, азимутов и времени перелёта
geo = GeoCache(instance)

# 3. Запускаем решатель (~1.5 с на 38 сёл)
result = ALNSSolver(seed=42, iterations=120).solve(instance, geo=geo)

# 4. Готовый JSON-контракт для Streamlit / FastAPI / фронтенда
payload = result.to_json_dict()
print(payload["kpis"]["cost_per_kg"], payload["kpis"]["net_benefit_rub"])
```

---

## 2. Карта файлов проекта

```text
.
├── pyproject.toml                 # Метаданные пакета и настройки pytest
├── README.md                      # Эта документация
├── uav_routing/                   # Чистое алгоритмическое ядро (не зависит от UI)
│   ├── __init__.py                # Публичный экспорт моделей, физики, данных и решателей
│   ├── models.py                  # Dataclasses-контракты и JSON-сериализация
│   ├── physics.py                 # Физика перелёта, АКБ, ветер, симулятор и быстрый оценщик
│   ├── synthetic_data.py          # Генератор графа Якутии (2 депо, 5 ЗС, 38 сёл, 3 сезона)
│   ├── solver_baselines.py        # 3 честных бейзлайна (Naive, Greedy, Classic Distance VRP)
│   ├── solver_alns.py             # ALNSSolver + insert_best_charger + ExactBranchAndBoundSolver
│   └── benchmark.py               # Скрипт 4 экспериментов и генератор графиков/отчётов
├── tests/
│   └── test_solver.py             # 12 юнит-тестов (физика, ограничения, ЭРА, Gap, детерминизм)
└── reports/                       # Автоматически генерируемые результаты бенчмарка
    ├── benchmark_results.json     # Полный JSON-дамп всех 4 экспериментов + пример вывода ALNS
    ├── benchmark_summary.md       # Сводка в Markdown-таблицах
    └── charts/                    # 4 PNG-графика и 4 интерактивных Plotly HTML-графика
        ├── 01_solver_comparison.{png,html}
        ├── 02_optimality_gap.{png,html}
        ├── 03_ablation_study.{png,html}
        └── 04_sensitivity_analysis.{png,html}
```

---

## 3. Архитектура и поток данных

```mermaid
flowchart TD
    IN["ProblemInstance (nodes, depots, chargers, fleet S/M/L, orders, weather)"] --> GEO["GeoCache (dist, bearing, edge_hours_map)"]
    GEO --> SOL{"Выбор решателя"}
    SOL -->|"Основной (<2 с)"| ALNS["ALNSSolver: CW -> ALNS (3 Destroy / 3 Repair) -> Local Search -> Merge -> Economic Prune"]
    SOL -->|"Эталон (N<=9)"| EXACT["ExactBranchAndBoundSolver: B&B перестановок + Set-Partitioning DP"]
    SOL -->|"Бейзлайны"| BASE["Naive / Greedy / ClassicDistanceVRP"]

    ALNS --> FAST["fast_evaluate_route + insert_best_charger"]
    EXACT --> FAST
    FAST --> SIM["simulate_route_energy (полная проверка трека, АКБ, 20% резерва, ЭРА)"]
    BASE --> SIM

    SIM --> MET["build_solution_metrics + _build_explainable_decisions"]
    MET --> OUT["SolverResult -> .to_json_dict() / benchmark.py -> reports/"]
```

Ключевой принцип разделения ответственности: **решатели не знают о конкретном регионе Якутии**. Вся география, тарифы наземной альтернативы, станции зарядки, состав флота и погода приходят через `ProblemInstance`.

---

## 4. Подробный разбор модулей

### 4.1. `uav_routing/models.py` — контракты данных
Все структуры реализованы на `@dataclass(slots=True)` для минимальных накладных расходов в циклах оптимизации и снабжены `.to_dict()`:

- **`Node`** — узел графа (`node_type`: `"DEPOT" | "CHARGER" | "CUSTOMER"`), координаты `lat, lon`, `population`, `children`, тип связности `access_type` (`"YEAR_ROUND" | "FERRY_ICE" | "WINTER_ROAD" | "NO_ROAD"`), флаг и радиус покрытия связи `has_lte`, `lte_radius_km`.
- **`Charger`** — зарядная или swap-станция: `mode` (`"swap"` — быстрая смена АКБ до 100%, `"fast_charge"` — частичная дозарядка), `turnaround_min`, `charge_cost_rub`, `capacity_slots`, `has_lte_sync`, `enabled` (позволяет мгновенно отключать станции в UI или sensitivity-тестах).
- **`UAVType`** — профиль класса БПЛА (`"S" | "M" | "L"`): масса/объём/масса пустого, `cruise_speed_kmh`, `battery_kwh`, коэффициенты расхода энергии `base_power_kw`, `mass_power_coeff`, погодные лимиты (`min_temp_c`, `max_wind_ms`, `max_gust_ms`, `icing_tolerant`), экономика (`cost_per_hour_rub`, `turnaround_min`, `fixed_ops_cost_rub`, `era_cost_per_flight_rub`, `service_min_per_stop`) и флаги допуска (`era_lk_active`, `drone_id_enabled`).
- **`Order`** — консолидированная заявка узла: `delivery_kg`, `backhaul_kg`, `volume_l`, `backhaul_volume_l`, `category` (`"med" | "ecom" | "bank_cash" | "spare_parts"`), `priority`, `deadline_hours`, флаг изоляции отсека `exclusive_compartment`, экономическая ценность (`alt_cost_rub`, `backhaul_alt_value_rub`, `urgency_value_rub`). Метод `effective_value_rub(allow_backhaul=True)` возвращает суммарную альтернативную ценность выполнения заказа.
- **`WeatherConditions`** — срез погоды: `temp_c`, `wind_speed_ms`, `wind_from_deg` (метеорологический азимут — *откуда* дует ветер), `gusts_ms`, `rh_pct`, `precip_mm`, `season_mode`. Свойство `icing_risk` истинно при `-10.0 <= temp_c <= 2.0` и (`rh_pct >= 85.0` или `precip_mm > 0.1`).
- **`RouteStop` и `RoutePlan`** — пошаговый трек рейса (`cargo_onboard_kg`, `battery_kwh_before/after`, `battery_pct_before/after`, `leg_dist_km`, `leg_energy_kwh`, `leg_flight_min`, `link_state`: `"LTE_ONLINE" | "BLIND_OFFLINE"`) и сводные показатели рейса с раздельными флагами (`feasible`, `energy_feasible`, `weather_feasible`, `era_feasible`, `capacity_feasible`, `violation_reasons`, `fpl_status`).
- **`OrderDecision`** — решение по каждому заказу (`status`: `"SERVED" | "GROUND_ONLY" | "DEFERRED"`, `allocated_cost_rub`, `cost_per_kg_rub`, `alt_value_rub`, человекочитаемое поле `decision_reason`).
- **`SolutionMetrics` и `SolverResult`** — агрегированные KPI и метод `to_json_dict()`, возвращающий словарь со структурой:
  `{"solver_name", "runtime_ms", "weather_snapshot", "kpis", "routes", "unserved_orders", "decisions"}`.

---

### 4.2. `uav_routing/physics.py` — физическая и экономическая модель

1. **Геометрия и ветер:**
   - `haversine_km(lat1, lon1, lat2, lon2)` ($R = 6371.0$ км), `route_distance_km(...)` ($d = d_{\text{hav}} \cdot k_{\text{detour}}$, по умолчанию $1.08$).
   - `bearing_deg(...)` — путевой азимут $[0, 360)$.
   - `wind_projection_kmh(bearing_deg_val, weather)` — проекция вектора скорости ветра (направлен в `(wind_from_deg + 180) % 360`) на курс сегмента.
2. **Энергия перелёта сегмента (`edge_flight_stats`, `energy_edge_kwh`):**
   - Мощность: `power_kw = base_power_kw + mass_power_coeff * (empty_mass_kg + cargo_mass_kg)`.
   - Путевая скорость: `v_ground = max(15.0, cruise_speed_kmh + wind_projection_kmh)`.
   - Время и энергия: `flight_hours = dist_km / v_ground`, `energy_kwh = power_kw * flight_hours`.
3. **Температурная деградация АКБ и резерв:**
   - `temp_degradation_factor(uav, temp_c)`: `0.0` при `temp_c < uav.min_temp_c`; `1.0` при `temp_c >= 0.0`; иначе `max(0.0, 1.0 - 0.01 * abs(temp_c))`.
   - `effective_battery_kwh = battery_kwh * temp_degradation_factor(...)`.
   - `available_battery_kwh = effective_battery_kwh * (1.0 - reserve_ratio)` (по умолчанию `reserve_ratio = 0.20`).
4. **Допуск бортов и совместимость грузов:**
   - `check_uav_eligibility(uav, weather, era_check_required=True)` проверяет ПП №83 (`era_lk_active`, `drone_id_enabled`), минимальную температуру, ветер, порывы и риск обледенения (`fpl_status`: `"READY" | "BLOCKED_ERA" | "BLOCKED_WEATHER"`).
   - `orders_compatible(orders)` запрещает смешивать категории в одном рейсе, если хотя бы у одного заказа `exclusive_compartment=True`.
5. **Зарядка, стоимость и симуляция (`fast_evaluate_route` vs `simulate_route_energy`):**
   - На каждом узле доставки разгружается `delivery_kg` (и `volume_l`) и загружается `backhaul_kg` (и `backhaul_volume_l`), масса и объём проверяются после каждого шага.
   - На включённой станции `CHARGER`: при `mode == "swap"` АКБ сменяется до 100% `eff_cap` за `turnaround_min`; при `mode == "fast_charge"` выполняется **частичная дозарядка** ровно до энергии, необходимой до следующей зарядки/депо + 20% резерва (ограничена сверху `eff_cap`, время пропорционально добавленной энергии, минимум `5.0` мин).
   - Полная стоимость рейса:
     `cost_total_rub = cost_per_hour_rub * (flight_min / 60) + fixed_ops_cost_rub + sum(charge_cost_rub) + 0.15 * cost_per_hour_rub * (charge_min / 60) + era_cost_per_flight_rub` (`CHARGE_STANDBY_RATE = 0.15`).
   - `GeoCache` предвычисляет матрицы `dist`, `bearing`, `nearest_depot` и кэширует `get_edge_hours_map(uav, weather)` по ключу скорости и ветра, чтобы в циклах поиска не пересчитывать тригонометрию.
   - `build_solution_metrics` считает `net_benefit_rub` **только по физически выполнимым маршрутам** (`r.feasible == True`), а в `planned_net_benefit_rub` сохраняет прибыль по всем запланированным маршрутам (включая сорвавшиеся по батарее у бейзлайнов).

---

### 4.3. `uav_routing/synthetic_data.py` — генератор данных Якутии
- `build_default_fleet(era_active_classes=("S", "M", "L"))` — параметры ТТХ трёх классов:
  - `S`: 10 кг / 30 л, 15 кг пустой, 50 км/ч, 1.8 кВт·ч, `min_temp = -20°C`, `8 000 ₽/ч`;
  - `M`: 25 кг / 90 л, 45 кг пустой, 85 км/ч, 8.0 кВт·ч, `min_temp = -35°C`, `18 000 ₽/ч`;
  - `L`: 150 кг / 400 л, 180 кг пустой, 110 км/ч, 40.0 кВт·ч, `min_temp = -40°C`, `45 000 ₽/ч`, ПОС (`icing_tolerant=True`).
- `get_season_weather(season_mode, temp_override_c=None)` — три пресета: `"summer"` (`+16°C`), `"offseason_ice_drift"` (`-10°C`, ветер `5.8 м/с`), `"winter_cold"` (`-25°C`, ветер `4.5 м/с`).
- `YAKUTIA_DEPOTS` (Якутск, Покровск), `YAKUTIA_CHARGERS` (Нижний Бестях, Майя, Октёмцы, Тюнгюлю, Борогонцы) и `_SETTLEMENT_SPECS` (38 реальных сёл в радиусе 200 км с координатами, населением, `access_type` и `has_lte`).
- `generate_yakutia_instance(...)` генерирует полный инстанс с `seed=42`, калибруя спрос и сезонную стоимость альтернативы; `generate_hangalassky_cluster(...)` строит компактный 8-узловой кластер вокруг Покровска для замера `Optimality Gap`.

---

### 4.4. `uav_routing/solver_baselines.py` — 3 бейзлайна
1. **`NaivePointToPointSolver`** — маятник «ближайшее депо → 1 заказ → депо», без стакинга, зарядок и фильтра выгодности. Подбирает минимальный класс БПЛА по весу, объёму и номинальному паспортному радиусу (`_nominal_catalog_range_km`).
2. **`GreedyStackingSolver`** — жадный ближайший сосед по массе, объёму и статическому радиусу (без учёта веса в формуле энергии, холода, ветра, зарядок и экономического фильтра).
3. **`ClassicDistanceVRPSolver`** — классический Clarke-Wright + 2-opt по километрам с ориентиром на номинальный паспортный радиус (игнорирует деградацию АКБ на морозе, влияние груза, ветер и резерв 20%). Затем все маршруты честно прогоняются через `simulate_route_energy`, что позволяет измерить реальный `%` физически невыполнимых рейсов (`energy_feasible_pct`).

---

### 4.5. `uav_routing/solver_alns.py` — основной и точный решатели

#### Вспомогательные процедуры маршрута
- **`insert_best_charger(depot_id, cust_seq, orders, uav, instance, geo, max_chargers=2, allow_backhaul=None)`** — сначала проверяет прямой полёт; если запас АКБ падает ниже 20% на ребре `breach_leg`, предварительно отсекает безнадёжные маршруты по нижней оценке энергии `min_energy_base` и рекурсивно (глубина до `max_chargers`) вставляет лучшие включённые `CHARGER` по минимальному крюку.
- **`select_best_uav_and_chargers(...)`** — выбирает среди допустимых классов `("S", "M", "L")` комбинацию «класс БПЛА + последовательность зарядок», максимизирующую `net_benefit_rub` (при равенстве — минимум `total_energy_kwh`).
- **`optimize_route_sequence(...)`** — внутримаршрутный локальный поиск: пробует обращение всего кольца (учёт асимметрии веса/ветра при равной длине), сортировку по убыванию чистого сброса `delivery_kg - backhaul_kg`, `2-opt`, `relocate` и парные перестановки `swap` с оценкой прямых кандидатов и топ-4 прокси-кандидатов с зарядками.

#### Пайплайн `ALNSSolver.solve(instance, geo=None)`
1. **Этап 1 (Инициализация):** `_build_cw_initial_routes` — модифицированный Clarke-Wright по прибыли с пересчётом реальной физики, зарядок и классов `S/M/L` (проверка топ-25 пар с наибольшей экономией расстояния на каждом шаге слияния), затем полировка `optimize_route_sequence`.
2. **Этап 2 (ALNS, по умолчанию `iterations=120`):**
   - **3 Destroy-оператора** (`_destroy_solution`): `0` — `worst_cost_removal` (наихудший маржинальный вклад заказа), `1` — `related_geo_removal` (близость по расстоянию и массе), `2` — `underloaded_route_removal` (снятие слабых/недогруженных маршрутов).
   - **3 Repair-оператора** (`_repair_solution`): `0` — `greedy_profit_insertion`, `1` — `regret2_insertion` (с инкрементальной таблицей кэша `cached_eval`), `2` — `charger_aware_insertion` (приоритет удалённым ценным точкам и разрешение 2 зарядок). В каждой итерации в пул ремонта попадают разрушенные заказы + до 4 случайных заказов из `unserved_pool`.
   - **Адаптивные веса и Simulated Annealing:** обновление весов операторов каждые 20 итераций (`rho=0.25`, награды `15 / 6 / 2`), охлаждение `temp *= 0.982`, периодический локальный поиск каждые 25 итераций.
3. **Этап 3 (Консолидация, смены и экономический прунинг):**
   - Попытка добрать оставшиеся заказы из `best_pool`.
   - `_merge_routes_pass` — пост-ALNS склейка раздробленных маршрутов, если объединение повышает `net_benefit_rub`.
   - `_enforce_fleet_shift_budget` — проверка суммарного времени работы по каждому классу `S/M/L` (`<= fleet_counts[cls] * max_shift_hours * 60`).
   - `_economic_prune` — удаление из маршрутов заказов, чей маржинальный вклад отрицателен, и отсев убыточных маршрутов (`net_benefit <= 0`).
4. **Этап 4 (Верификация и объяснения):** финальный `simulate_route_energy` на всех маршрутах и `_build_explainable_decisions`, формирующий `decision_reason` для `SERVED`, `GROUND_ONLY` и `DEFERRED` (с диагностикой причины: ЭРА-ГЛОНАСС, погода, нехватка дальности/смен или невыгодная цена `₽/кг` по сравнению с альтернативой).

#### Эталонный `ExactBranchAndBoundSolver` (`N <= 9`)
1. Для каждой допустимой по весу/объёму/совместимости маски подмножества заказов находит **гарантированно оптимальный одиночный маршрут** по всем депо методом ветвей и границ (Branch-and-Bound по перестановкам с отсечением по нижней оценке стоимости оставшихся рёбер `sub_fixed_lb + dist_lb * sub_cost_per_km_lb`).
2. Решает точную задачу Prize-Collecting Set-Partitioning методом ДП по подмаскам за $O(3^N)$, возвращая глобальный оптимум.

---

### 4.6. `uav_routing/benchmark.py` и `tests/test_solver.py`
- `benchmark.py` запускает 4 блока (`run_solver_comparison`, `run_optimality_gap`, `run_ablation_study`, `run_sensitivity_analysis`), строит графики Matplotlib + Plotly и сохраняет JSON и Markdown в `reports/`.
- `tests/test_solver.py` содержит 12 тестов, проверяющих физику сброса тяжелого груза первым, деградацию АКБ, равенство `fast_evaluate_route == simulate_route_energy`, спасение маршрута зарядкой, соблюдение жёстких ограничений в 3 сезонах, блокировку ЭРА-ГЛОНАСС, отсев убыточного заказа, превосходство над `Naive`/`Greedy`, детерминированность по `seed` и `optimality_gap <= 5%` против `ExactBranchAndBoundSolver`.

---

## 5. Критичные инварианты (что нельзя сломать при правках)

1. **Единая математика в `fast_evaluate_route` и `simulate_route_energy`.** Если меняете формулу энергии, частичной зарядки, `CHARGE_STANDBY_RATE` или стоимости рейса — обязательно правьте обе функции синхронно и проверяйте тестом `test_fast_eval_matches_full_simulation`.
2. **Одинаковый оценщик у `ALNSSolver` и `ExactBranchAndBoundSolver`.** Оба используют `select_best_uav_and_chargers` и `fast_evaluate_route`, поэтому при корректной реализации гарантируется `ALNS <= Exact` и честный `optimality_gap_pct >= 0`.
3. **Строгая детерминированность.** В решателях нельзя использовать `time.perf_counter()` как критерий остановки и нельзя итерироваться по `set` в порядке, влияющем на выбор `rng` или порядок перебора (все коллекции должны иметь стабильный порядок).
4. **Бюджет скорости `< 2 с` на 38 узлах.** Производительность `ALNSSolver` держится на 4 механизмах:
   - кэш перелётов `GeoCache.get_edge_hours_map`;
   - мгновенная нижняя оценка `min_energy_base` до запуска рекурсивного поиска зарядок в `insert_best_charger`;
   - ограничение поиска вставки топ-3 ближайшими маршрутами и топ-2 позициями в `_best_insertion_for_order` / `_second_best_insertion_for_order`;
   - кэш таблицы `cached_eval` в Regret-2 и семплирование не более 4 невыполненных заказов в пул ремонта.

---

## 6. Гайд по будущим доработкам (точки расширения)

| Задача доработки | Куда вносить изменения | Что учесть |
|---|---|---|
| **Подключение реального `settlements.csv` и Open-Meteo API/Parquet** | Создать загрузчик (например, `uav_routing/data_loader.py`), возвращающий `ProblemInstance` | Не фильтровать `settlements.csv` по `federal_distinct` (в РФ есть 372 строки с пустым значением — фильтровать по `region`/`region_code`); `WeatherConditions` легко конструируется из почасового среза Open-Meteo (`temperature_2m`, `wind_speed_100m`, `wind_direction_100m`, `wind_gusts_10m`, `relative_humidity_2m`, `precipitation`). |
| **Масштабирование на другой регион (Сахалин, Тикси, ЯНАО) или всю Якутию (591 НП)** | Входные `nodes`, `depots`, `chargers` в `ProblemInstance` | При `N > 60` заказов перед `ALNSSolver` добавить пространственную кластеризацию заказов по ближайшим опорным хабам (`depots`) на батчи по 25–45 узлов. |
| **Учёт пропускной способности зарядок (`Charger.capacity_slots`) и окон доставки `[earliest, latest]`** | `RouteStop` (добавить `arrival_min`, `departure_min`), проверка в `fast_evaluate_route` / `simulate_route_energy` + таймлайн слотов в `ALNSSolver` | Сейчас `capacity_slots` хранится в модели `Charger`, но не конкурирует между разными рейсами во времени — для многорейсового расписания нужно трекать занятость слотов по времени дня. |
| **Обход запретных зон OSM (`osm_zones_yakutia.geojson`)** | `GeoCache.__init__` в `physics.py` | Вместо единого `k_detour = 1.08` можно вычислять реальную длину и азимут обходной полилинии только для рёбер, пересекающих буферы аэродромов/запретных зон. |
| **Интеграция со Streamlit / FastAPI и модулем оффлайн-связи `Store-and-Forward`** | Внешний слой (`app/` или `api/`), использующий `SolverResult.to_json_dict()` | В `RouteStop` уже выдаются координаты, остаток АКБ (%) и `link_state` (`"LTE_ONLINE"` / `"BLIND_OFFLINE"`), что напрямую стыкуется с симулятором SHA-256 буфера и предполётным чекером ФПЛ. |
| **Точный решатель при `N > 9` (опционально `OR-Tools`)** | Отдельный класс-адаптер рядом с `ExactBranchAndBoundSolver` в `solver_alns.py` | Учесть, что стандартный `OR-Tools Routing` не поддерживает нелинейную зарядку и массу-зависимую энергию напрямую без пользовательских `Dimension` и `TransitCallback` на каждый класс БПЛА. |
