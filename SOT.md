# SOT.md — Single Source of Truth (AirBridge Ops / Aviahack 12.26)

> **Назначение документа:** единый источник правды (`Source of Truth`) для разработчиков и следующего AI-агента.
> **Дата фиксации:** 2026-12-05 (финальный день до MVP / питч-защиты 2026-12-06).
> **Кейс:** «ЭРА-ГЛОНАСС: регулярная дрон-логистика на Дальнем Востоке и в Арктике (пилот — Республика Саха / Якутия)».

---

## 1. TL;DR для нового агента

- **Рабочая директория:** `/home/todyass/Documents/HQ/PROJECTS/CODE/COMPLICATED/Aviahack 12.26`
- **Git-ветка:** `main` (локально **на 3 коммита впереди** `origin/main` после `e777475`; изменения **НЕ запушены** — не делай `git push` без явной команды пользователя).
- **Python-окружение:** `.venv` на **Python 3.13** (`numpy`, `pandas`, `matplotlib`, `plotly`, `pytest`).
  - Важно: `keplergl`, `pydeck`, `folium` в `.venv` **не установлены** (и не требуются): `uav_routing/kepler_export.py` генерирует CSV + конфиг для официального `kepler.gl/demo` и автономную HTML-карту `reports/kepler/sakha_kepler_map.html` на `Deck.gl@8.9.35 + MapLibre GL@3.6.2` с бесплатными тайлами CARTO Dark Matter (без Mapbox-токена).
- **Роль документов в репозитории:**
  - `SOT.md` (этот файл) — **актуальное состояние репо, коммитов, контрактов, проверенных цифр, известных проблем и бэклога** (перекрывает устаревшие списки файлов в раннем `README.md`).
  - `README.md` — детальное математическое и техническое описание базового ядра (`models.py`, `physics.py`, `solver_alns.py`, `solver_baselines.py`).
  - `research/00..05*.md` — верифицированное исследование кейса, источников, данных (включая `settlements.csv`, Open-Meteo, Geofabrik OSM) и маппинг на 11 слайдов (`pres.txt`).
  - `TEAM_BRIEF.txt` — короткая памятка для команды.

---

## 2. Жёсткие ограничения кейса (Red Lines — не нарушать)

1. **Ноль изменений в госсистеме «ЭРА-ГЛОНАСС» и ноль закрытых данных.** AirBridge Ops — внешний планировщик/оператор, работающий рядом с ГАИС «ЭРА-ГЛОНАСС» строго по открытым правилам (ПП РФ №83: проверка активности ЛК + Drone ID, стандартный ФПЛ в ОрВД).
2. **Обязательная обработка потери сотовой связи в полёте** (влияет на архитектурный критерий жюри). В коде уже поддержаны `Node.has_lte`, `RouteStop.link_state` (`"LTE_ONLINE"` / `"BLIND_OFFLINE"`) и концепция буфера `Store-and-Forward` со сбросом телеметрии через LTE/swap-станции.
3. **Один платящий заказчик** (финальный выбор ожидает ответа куратора Елизаветы `@like_elizabeth`). Код в `uav_routing` заказчик-агностичен (`Order.category`: `"med" | "ecom" | "bank_cash" | "spare_parts"`).
4. **Географический фокус «локально (Саха) → глобально»:** MVP и пилот 2027 — только **Республика Саха (Якутия)**, при этом решатели полностью регион-независимы и принимают любой `ProblemInstance`.
5. **Честность данных:** разделять `[Факт]`, `[Расчёт]`, `[Синтетика]`, `[Допущение]` во всех отчётах, интерфейсах и слайдах. Не выдумывать статистику и не «подкручивать» тесты.

---

## 3. История коммитов и актуальная карта репозитория

### Коммиты (в хронологическом порядке на ветке `main`)
1. `e777475` — `Initial commit: AirBridge Ops HF-EVRP-PC-L UAV routing engine` *(на `origin/main`)*
   - Базовое ядро: `uav_routing/{__init__,models,physics,synthetic_data,solver_baselines,solver_alns,benchmark}.py`, `tests/test_solver.py`, `README.md`, `research/00..05*.md`, `TEAM_BRIEF.txt`, исходные материалы кейса.
2. `07eb225` — `feat(benchmark): add 0-charger baseline, S+M pilot comparison and station economics`
   - В `uav_routing/benchmark.py` добавлены: режим **0 зарядок** (`charger_counts=[0, 1, 3, 5]`, передача `allow_chargers=(n_ch > 0)`), прямое сравнение **с зарядками vs без зарядок** на реалистичном пилотном флоте **2027 S+M** (`S=6, M=6, L=0`) для `offseason_ice_drift (-10°C)` и `winter_cold (-20°C)` (`chargers_pilot_sm`), расчёт `compute_station_economics()` (`CAPEX 4.0M ₽/ст`, `OPEX 150k ₽/мес/ст`), график `reports/charts/05_chargers_vs_no_chargers.{png,html}`, обновлены `reports/benchmark_results.json` и `reports/benchmark_summary.md`.
3. `27a5d51` — `feat(elrp): add automatic optimal swap-charger placement optimizer and tests`
   - Создан `uav_routing/charger_placement.py` (ELRP — *Electric Location-Routing Problem*):
     - `score_candidate_sites()` — отбирает все не-депо узлы с `has_lte=True` и ранжирует по изолированному спросу (`access_type != "YEAR_ROUND"`) в радиусе 90 км;
     - `optimize_charger_placement()` — Greedy Forward Selection с двухсезонным взвешенным ALNS (`0.65 * offseason(-10°C) + 0.35 * winter(-20°C)`) на пилотном флоте `S=6, M=6, L=0` + проверка стабильности по второму seed. Автоматически выбрал **`K* = 3` станции: Тюнгюлю, Майя, Кердём**.
   - Созданы `tests/test_charger_placement.py`, `reports/charger_placement_results.json`, `reports/charger_placement_summary.md`, `reports/charts/06_elrp_charger_placement.{png,html}`.
4. `664c66a` — `feat(viz): add Kepler.gl CSV/config exporter and standalone 3D Sakha map`
   - Создан `uav_routing/kepler_export.py` (`export_kepler_bundle()`): автоматически подхватывает оптимальные станции из `reports/charger_placement_results.json`, прогоняет ALNS на пилотном флоте `S=6, M=6, L=0` и выгружает 7 файлов в `reports/kepler/`:
     - `kepler_demand_hexbin.csv` (точки спроса для Hexbin в Kepler.gl),
     - `kepler_routes_arcs.csv` (все сегменты маршрутов ALNS),
     - `kepler_pilot_3routes.csv` (3 флагманских маршрута пилота 2027),
     - `kepler_stations.csv` (2 депо + 3 выбранные ELRP-станции с `elrp_rank` и `selected_by`),
     - `kepler_config.json` (конфиг Kepler.gl v1),
     - `sakha_kepler_map.html` (автономная 3D-карта Deck.gl + CARTO Dark Matter с 3D Hexbin, дугами и тумблером «Все маршруты ALNS / 3 маршрута пилота 2027»),
     - `README_KEPLER.md`.
5. `f6acb6a` — `docs: add SOT.md project source of truth and agent handoff`
6. `22b3d84` & `0dc9065` — добавлены адаптер недельных CSV в кг `uav_routing/data_loader.py` (`load_weekly_csv`, `load_weekly_csv_text`, `export_service_datasets`, `export_sample_team_csv` + авто-сплит грузов >20 кг), интерактивное веб-демо без внешних фреймворков `uav_routing/demo_server.py` (порт `8080`, RFC-чистый JSON без `NaN`), `tests/test_data_loader.py`, пример `data/sample_team_weekly_orders.csv` и выгрузка `reports/service_output/{routes_executed,order_decisions}.csv`.
7. *(Текущие изменения)* —
   - **`uav_routing/charger_placement.py` унифицирован с `data_loader.py`:** `optimize_charger_placement()` и CLI (`--csv`, `--week`, `--depots`, `--fleet`) теперь работают напрямую на командном недельном CSV в кг (а не только на синтетике); исправлен баг агрегации нескольких заказов/категорий на одном узле в `score_candidate_sites()`.
   - **`uav_routing/demo_server.py` (карта + живой ELRP):** добавлена интерактивная 2D-карта на **Leaflet@1.9.4 + CARTO Dark Matter** с автоматическим определением WebGL (работает даже когда WebGL отключён в браузере), переключением 2D/3D, аварийным офлайн-SVG режимом, эндпоинтом `POST /api/elrp` и кнопкой **«Подобрать вышки (ELRP) по этим данным»** (подбирает станции по активному CSV и тут же прокидывает их в `/api/solve`).

### Примечание по импортам
`uav_routing/__init__.py` пока экспортирует только модули из `e777475` (`models`, `physics`, `synthetic_data`, `solver_baselines`, `solver_alns`). Новые модули импортируются напрямую:
```python
from uav_routing.charger_placement import score_candidate_sites, optimize_charger_placement
from uav_routing.kepler_export import export_kepler_bundle
from uav_routing.data_loader import load_weekly_csv, load_weekly_csv_text, export_service_datasets
from uav_routing.demo_server import solve_demo_request, start_demo_server
```

---

## 4. Архитектура, контракты данных и реализация времени

### 4.1. Контракты в `uav_routing/models.py`
Все структуры — `@dataclass(slots=True)` с `.to_dict()`:
- `Node(node_id, name, node_type, lat, lon, population, children, access_type, has_lte, lte_radius_km, district)`
  - `node_type`: `"DEPOT" | "CHARGER" | "CUSTOMER"`
  - `access_type`: `"YEAR_ROUND" | "FERRY_ICE" | "WINTER_ROAD" | "NO_ROAD"`
- `Charger(node_id, name, lat, lon, mode="swap", turnaround_min=10.0, charge_cost_rub=1000.0, capacity_slots=4, has_lte_sync=True, enabled=True)`
- `UAVType`: классы `"S"` (10 кг / 50 км/ч / 1.8 кВт·ч / min `-20°C` / `8 000 ₽/ч`), `"M"` (25 кг / 85 км/ч / 8.0 кВт·ч / min `-35°C` / `18 000 ₽/ч`), `"L"` (150 кг / 110 км/ч / 40.0 кВт·ч / min `-40°C` / `45 000 ₽/ч`, ПОС).
- `Order(order_id, node_id, delivery_kg, backhaul_kg, volume_l, backhaul_volume_l, category, priority, deadline_hours, exclusive_compartment, alt_cost_rub, backhaul_alt_value_rub, urgency_value_rub)`
  - `category`: `"med" | "ecom" | "bank_cash" | "spare_parts"`
  - `exclusive_compartment=True` (например, `bank_cash`) запрещает смешивать категории в одном рейсе (`orders_compatible`).
- `WeatherConditions(temp_c, wind_speed_ms, wind_from_deg, gusts_ms, rh_pct, precip_mm, season_mode)`
- `RouteStop`, `RoutePlan`, `OrderDecision`, `SolutionMetrics`, `ProblemInstance`, `SolverResult.to_json_dict()`.

### 4.2. Что сейчас реальное, а что синтетика под капотом
| Слой | Статус | Детали |
|---|---|---|
| Подложка карты (`sakha_kepler_map.html`) | **[Факт]** | Реальные тайлы CARTO Dark Matter (OSM) по Центральной Якутии (`62.0°N, 129.8°E`). |
| Координаты и НП (`synthetic_data.py`) | **[Факт + Кураторский срез]** | 2 реальных депо (`YAKUTSK`, `POKROVSK`) + 38 реальных сёл Центральной Якутии с реальными `lat/lon`, населением и типом связности (`transins.ru`). Пока это срез пилота, а не все 591–635 НП Якутии. |
| Погода | **[Калибровка Open-Meteo]** | Пресеты `summer (+16°C)`, `offseason_ice_drift (-10°C, 5.8 м/с)`, `winter_cold (-25°C, 4.5 м/с)`; живой парсинг почасовых рядов 2025 года ещё не подключён в рантайм. |
| Заказы и объёмы | **[Синтетика]** | Детерминированный генератор (`seed=42`), откалиброванный от норматива ЦРБ (~0.08 кг/чел/мес), без сырого дампа POI из OSM и реальных накладных. |
| Рёбра и обход зон | **[Упрощение]** | `haversine_km * k_detour` (`k_detour=1.08`), без `.osm.pbf`-графа дорог и без полигонов запретных зон. |

### 4.3. Как реализовано время и «недельные ограничения» (частый вопрос команды)
- **Внутри одного рейса (`uav_routing/physics.py:471-473`):**
  ```python
  total_time_min = total_flight_min + total_charge_min + service_min + uav.turnaround_min
  time_ok = (total_time_min / 60.0) <= min(instance.max_shift_hours, min_deadline_h)
  ```
- **Лимит смены по флоту (`uav_routing/solver_alns.py:1297-1321`, `_enforce_fleet_shift_budget`):**
  ```python
  max_mins[cls] = instance.fleet_counts.get(cls, 0) * instance.max_shift_hours * 60.0
  ```
  По умолчанию `max_shift_hours = 10.0`. Один БПЛА может выполнить несколько последовательных рейсов за смену, пока сумма их `total_time_min` помещается в бюджет класса.
- **Важно:** в `RouteStop` пока **нет** абсолютных таймстампов прилёта/вылета (`arrival_min`, `departure_min`), а `Charger.capacity_slots` не проверяет одновременную занятость слотов во времени.
- **Принятая семантика для MVP:** спрос (`orders`) накоплен за **неделю** (консолидированные посылки по сёлам), а наш решатель собирает их в **один 10-часовой лётный день** внутри недели (0 правок кода, физически честно: короткие рейсы, 20% резерв АКБ, лимит смены 10 ч). Размазывание на 7-дневный календарь — расширение уровня пилота, не блокер для MVP.

### 4.4. Критичные инварианты кода (нельзя ломать)
1. **`fast_evaluate_route == simulate_route_energy`** (`uav_routing/physics.py`) — формулы энергии, частичной зарядки, `CHARGE_STANDBY_RATE = 0.15` и стоимости обязаны совпадать до копейки (проверяется `test_fast_eval_matches_full_simulation`).
2. **`ALNSSolver` и `ExactBranchAndBoundSolver`** используют единый оценщик (`select_best_uav_and_chargers` + `fast_evaluate_route`), чтобы гарантировалось `ALNS <= Exact` и честный `optimality_gap_pct >= 0`.
3. **Строгий детерминизм по `seed`** — не использовать `time.perf_counter()` как критерий остановки и не завязывать логику на порядок обхода `set`.

---

## 5. Верифицированные цифры — Единый источник правды

> **Правило:** при обновлении презентации, UI или ответов жюри брать **только** эти точные числа из `reports/benchmark_summary.md`, `reports/charger_placement_summary.md` и `reports/kepler/kepler_pilot_3routes.csv`.

### 5.1. Сравнение 4 решателей (`offseason -10°C`, флот S+M+L, 3 пресет-зарядки, `seed=42`)
| Решатель | Себестоимость | Пробег | Загрузка | Backhaul | Чистая выгода (реализуемая) | Planned (вкл. срывы) | Выполнимость по АКБ | Рейсы / Зарядки | Время |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Naive Point-to-Point` | `7382.87 ₽/кг` | `5992.19 км` | `23.39%` | `35.15%` | `-211,857.91 ₽` | `-1,282,467.03 ₽` | `53.85%` | `39 / 0` | `3.62 мс` |
| `Greedy Stacking` | `6268.17 ₽/кг` | `4900.42 км` | `29.21%` | `35.15%` | `-234,637.79 ₽` | `-965,935.38 ₽` | `19.05%` | `21 / 0` | `4.65 мс` |
| `Classic Distance VRP` | `3569.78 ₽/кг` | `2529.92 км` | `45.18%` | `34.96%` | `+174,191.24 ₽` | `-174,670.02 ₽` | `42.86%` *(до `21.43%` при `-35°C`)* | `14 / 0` | `30.28 мс` |
| **`HF-EVRP-PC-L (ALNS)`** | **`1611.74 ₽/кг`** | **`899.33 км`** | **`68.84%`** | **`35.93%`** | **`+280,001.56 ₽`** | **`+280,001.56 ₽`** | **`100.00%`** | **`6 / 3`** | **`1712.36 мс`** |

- **Optimality Gap** (8-узловой Хангаласский кластер): `ExactBranchAndBound` = `61,325.65 ₽` (`9499.99 мс`) vs `ALNS` = `61,325.65 ₽` (`302.04 мс`) → **`Optimality Gap = 0.000%`** (~31× ускорение).
- **Ablation Study (`cost_per_kg` / `net_benefit_rub`):**
  1. Pendulums: `9978.30 ₽/кг` / `-289,079 ₽`
  2. + Stacking: `8471.72 ₽/кг` / `-249,514 ₽`
  3. + Rings & Weight-Order: `3454.95 ₽/кг` / `-49,631 ₽`
  4. + Chargers & Backhaul: `2924.72 ₽/кг` / `-23,104 ₽`
  5. + Economic Filter (Full): **`1611.74 ₽/кг` / `+280,002 ₽`**

### 5.2. Согласование «1 000 ₽/кг» vs «1 612 ₽/кг» (вопрос куратора #5)
- `1 611.74 ₽/кг` — средняя себестоимость по **всей 38-узловой сети** со смешанным флотом `S+M+L` (включая тяжёлые и дорогие борта `L` за `45 000 ₽/ч` и изолированные отсеки под инкассацию).
- На реалистичном **пилотном флоте 2027 `S+M` (`S=6, M=6, L=0`)** с 3 зарядками средняя себестоимость составляет **`1 154.31 ₽/кг`** (`-10°C`) и **`1 092.48 ₽/кг`** (`-20°C`), а в S+M+L sensitivity при `-20°C` и 3 ЗС — **`983.32 ₽/кг`**.
- На плотных приоритетных коридорах (медицина / переправа) себестоимость **`443–753 ₽/кг`**.

### 5.3. Сценарии 0 vs 1 vs 3 vs 5 зарядок на пилотном флоте 2027 (`S=6, M=6, L=0`)
Источник: `reports/benchmark_summary.md` (§§6–7). Допущения `[Допущение]` по станциям: `CAPEX = 4.0M ₽/ст`, `OPEX = 150k ₽/мес/ст`.

| Сезон / °C | Зарядок | Доля выполн. заказов | Выгода / нед | Себестоимость | Смен АКБ | Пробег | Окупаемость (пилот / при 2× масштабе) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `offseason -10°C` | 0 | `33.33%` | `254,723 ₽` | `1088.32 ₽/кг` | 0 | `502.66 км` | `0.0 / 0.0 мес` |
| `offseason -10°C` | 1 | `38.46%` | `253,771 ₽` | `1072.71 ₽/кг` | 1 | `532.21 км` | `4.6 / 2.1 мес` |
| **`offseason -10°C`** | **3** | **`41.03%`** | **`286,986 ₽`** | **`1154.31 ₽/кг`** | **2** | **`627.43 км`** | **`17.2 / 6.5 мес`** |
| `offseason -10°C` | 5 | `51.28%` | `327,204 ₽` | `1295.92 ₽/кг` | 4 | `873.41 км` | `35.8 / 10.7 мес` |
| `winter -20°C` | 0 | `25.64%` | `162,379 ₽` | `672.44 ₽/кг` | 0 | `258.54 км` | — |
| `winter -20°C` | 3 | `41.03%` | `171,743 ₽` | `1092.48 ₽/кг` | 2 | `588.67 км` | — |
| `winter -20°C` | 5 | `38.46%` | `192,196 ₽` | `951.93 ₽/кг` | 2 | `505.80 км` | — |

### 5.4. ELRP: автоматически выбранные Swap-станции (`reports/charger_placement_summary.md`)
Оптимальный набор по двухсезонной задаче размещения и маршрутизации (`0.65 * offseason + 0.35 * winter`): **`K* = 3` станции**:
1. **#1 Тюнгюлю** (`TYUNGYULYU`, Мегино-Кангаласский, `62.195, 130.713`) — взвешенная выгода `244,871 ₽` (`+22,469 ₽/нед`, покрытие `40.64%`, кумулятивная окупаемость `4.8 мес`).
2. **#2 Майя** (`MAYA`, Мегино-Кангаласский, `61.7372, 130.2811`) — `260,614 ₽` (`+15,743 ₽/нед`, `47.82%`, `10.8 мес`).
3. **#3 Кердём** (`KERDEM`, Хангаласский, `61.4314, 129.1956`) — `268,204 ₽` (`+7,590 ₽/нед`, `49.48%`, `19.3 мес`).
- На шаге `k=4` (Хаптагай) предельный прирост выгоды = **`+0.00 ₽`** (окупаемость падает до `33.8 мес`) → алгоритм автоматически останавливается на **`K* = 3`**.

### 5.5. Три канонических маршрута пилота 2027 (`reports/kepler/kepler_pilot_3routes.csv`)
1. **`R01_M` — Медкольцо ЦРБ (`M`, 53.32 км, 0 зарядок, `443.46 ₽/кг`, чистая выгода `+95,094.43 ₽`):**
   `POKROVSK -> TIT_EBYA -> KYSYL_YURYUYA -> KACHIKATTSY -> KERDEM -> POKROVSK` *(есть участки `BLIND_OFFLINE`)*.
2. **`R02_M` — Переправа WB/Сбер (`M`, 95.35 км, 0 зарядок, `752.54 ₽/кг`, `+89,015.37 ₽`):**
   `YAKUTSK -> NIZHNY_BESTYAKH -> MAYA -> YAKUTSK`.
3. **`R04_M` — Дальнее Заречье со Swap-зарядкой ЗС Тюнгюлю (`M`, 211.04 км, 1 зарядка в `CH_TYUNGYULYU`, `1834.94 ₽/кг`, `+38,747.30 ₽`):**
   `YAKUTSK -> MATTA -> BALYKTAKH -> CH_TYUNGYULYU -> OGORODTAKH -> SOTTINTSY -> YAKUTSK` *(участки `BLIND_OFFLINE` + сброс в `LTE_ONLINE`)*.

---

## 6. Статус замечаний куратора (7 пунктов)

| # | Замечание куратора | Статус | Где реализовано / Артефакты |
|---|---|---|---|
| 1 | Связать ЗС и оптимизацию маршрутов в одну идею | **Готово** | `uav_routing/charger_placement.py` (ELRP + ALNS), `reports/charger_placement_summary.md` |
| 2 | Заказчик (ответ Елизаветы) | **Ожидаем** | Ядро заказчик-агностично (`Order.category`) |
| 3 | CAPEX, OPEX и срок окупаемости станций | **Готово** | `benchmark.py:compute_station_economics()`, `charger_placement.py`, `reports/*_summary.md` |
| 4 | Сравнить сценарии с ЗС и без ЗС | **Готово** | `benchmark.py` (`0 vs 1 vs 3 vs 5`), `reports/charts/05_chargers_vs_no_chargers.{png,html}` |
| 5 | Согласовать `1000 ₽/кг` vs `1612 ₽/кг` | **Готово** | См. §5.2 выше (`S+M+L` 38 узлов vs `S+M` пилот vs коридоры) |
| 6 | Kepler.gl: Hexbin спроса, маршруты, станции | **Готово** | `uav_routing/kepler_export.py`, `reports/kepler/*`, `sakha_kepler_map.html` |
| 7 | Отрисовать 1–3 маршрута к чекпоинту + план пилота | **Готово** | `kepler_pilot_3routes.csv`, тумблер в `sakha_kepler_map.html`, `research/04_case_blueprint_by_criteria.md` |

---

## 7. Контракт интеграции реальных датасетов команды (реализован в `data_loader.py`)

Команда формирует недельный CSV спроса в **килограммах** (`kg`). Адаптер `uav_routing/data_loader.py` полностью поддерживает этот формат:

1. **Математика vs Визуализация:**
   - **Города/сёла = математические узлы графа** для `ALNSSolver` (дрон садится в НП, а не в случайной клетке гексагона).
   - **Hexbin (гексагоны H3/Kepler) = только слой визуализации и скоринга плотности спроса** поверх точек (`kepler_demand_hexbin.csv` / Deck.gl `HexagonLayer`).

2. **Поддерживаемая входная схема недельного CSV (пример: `data/sample_team_weekly_orders.csv`):**
   - **Обязательные колонки (в кг):** `settlement` (`name`), `latitude` (`lat`), `longitude` (`lon`), `delivery_parcels`, `delivery_medical`, `delivery_valuables`, `return_parcels`, `return_medical`, `return_valuables`.
   - **Опциональные колонки (дозаполняются автоматически):** `week`, `week_start`, `week_end`, `access_type`, `has_lte`, `population`, `children`, `district`.
   - **Как адаптер решает несостыковки автоматически:**
     - **Обогащение НП:** подтягивает `access_type`, `has_lte`, `population`, `district` по имени/координатам (`<= 8 км`) из базы НП Якутии (`_SETTLEMENT_SPECS`); для неизвестных сёл применяет геометрию берега Лены (`lon > 129.85 -> FERRY_ICE`) и порог 4G (`pop >= 900`).
     - **Разворот категорий:** 1 строка разворачивается в 1–3 заказа (`ecom`, `med` urgent, `bank_cash` urgent с `exclusive_compartment=True`).
     - **Авто-сплит >20 кг:** если недельный спрос по категории >20 кг (напр., Майя 65 кг), заказ делится пропорционально на батчи `<= 20 кг`, чтобы средние борта `M` (25 кг) выполняли его за несколько рейсов.
     - **Экономика альтернативы и сезон:** считает `alt_cost_rub` от `(кг, категории, access_type, сезона)` и выводит сезон (`offseason_ice_drift / winter_cold / summer`) из `week_start`.

3. **Выходные датасеты нашего обслуживания (`export_service_datasets`):**
   - `reports/service_output/routes_executed.csv` — рейсы БПЛА (`route_id`, `uav_class`, `fpl_status`, `stops_sequence`, `total_dist_km`, `charges_count`, `cost_per_kg_rub`, `net_benefit_rub`).
   - `reports/service_output/order_decisions.csv` — решение и причина (`SERVED / GROUND_ONLY / DEFERRED`, `decision_reason`) по каждому заказу.

4. **Критические грабли с сырыми датасетами:**
   - **НЕ запрашивать Overpass API по всей Сахе (`ISO3166-2=RU-SA`)** — сервер уходит в timeout. Брать локальный **Geofabrik** `far-eastern-fed-district-latest-free.gpkg.zip` или bbox `(60.5, 125.5, 63.5, 133.5)`.
   - **НЕ фильтровать `settlements.csv` по полю `federal_distinct`** — там 372 пустые строки; фильтровать по `region`/`region_code` или координатам Якутии.

---

## 8. Известные баги, нюансы и статус тестов (читать перед правками!)

1. **Статус `pytest` сейчас:**
   - `tests/test_data_loader.py` + `tests/test_charger_placement.py`: **6/6 passed** (`data_loader`, авто-сплит, обогащение, `demo_server` + HTTP roundtrip, ELRP).
   - `tests/test_solver.py`: **11/12 passed** — единственный провал на `tests/test_solver.py:229` (`test_alns_beats_naive_and_greedy_seed42`), где `assert alns.runtime_ms < 3000.0` при `ALNSSolver(seed=42, iterations=200)` (фактически ~`6349–9179 мс`; при `120` итерациях в бенчмарке `1712 мс`). Все функциональные, физические, экономические и feasibility-ассерты проходят.
   - **Запрещено:** молча ослаблять или удалять `assert alns.runtime_ms < 3000.0`. Либо ускорять горячие циклы в `solver_alns.py`, либо оставлять как tracked issue.

2. **Стохастическая немонотонность ALNS на одном seed:**
   - На полном флоте `S+M+L` при 120 итерациях добавление 1–3 зарядок на одном seed может дать небольшой шум (`-20°C`: `n_ch=1` дал `166.1k ₽` против `172.1k ₽` при `n_ch=0`).
   - В `uav_routing/charger_placement.py` это сглажено двухсезонным взвешиванием (`0.65 / 0.35`) и проверкой стабильности на `seed+1`.

---

## 9. CLI-команды и приоритетный бэклог для следующего агента

### Основные команды (из корня репозитория)
```bash
# 1. Быстрые тесты нового адаптера, веб-демо и ELRP (6/6 passed)
.venv/bin/pytest -v tests/test_data_loader.py tests/test_charger_placement.py

# 2. Запуск живого интерактивного веб-демо (http://127.0.0.1:8080)
.venv/bin/python -m uav_routing.demo_server --port 8080

# 3. Прогон недельного CSV команды и генерация service_output CSV
.venv/bin/python -m uav_routing.data_loader

# 4. Полный бенчмарк (4 решателя, Optimality Gap, Ablation, Sensitivity, 0 vs 1 vs 3 vs 5 ЗС)
.venv/bin/python -m uav_routing.benchmark

# 5. Автоподбор оптимальных Swap-зарядок (ELRP -> K*=3: Тюнгюлю, Майя, Кердём)
.venv/bin/python -m uav_routing.charger_placement
# Или сразу по командному CSV в кг:
.venv/bin/python -m uav_routing.charger_placement --csv data/sample_team_weekly_orders.csv --max-stations 3 --top-m 6

# 6. Экспорт CSV для Kepler.gl + генерация автономной 3D-карты sakha_kepler_map.html
.venv/bin/python -m uav_routing.kepler_export
```

### Приоритетные следующие шаги (до защиты)
1. **Прогнать реальный CSV команды**, когда ребята его докинут — либо загрузив прямо в браузер в `demo_server` (`http://127.0.0.1:8080`), либо через `load_weekly_csv(...)`.
2. **Опционально — ускорение `ALNSSolver` под бюджет `< 3000 мс` на 200 итерациях:** профилировать `_best_insertion_for_order` / `insert_best_charger` в `solver_alns.py`, чтобы `tests/test_solver.py` стал 12/12 зелёным без изменения тестов.
3. **Опционально — живой срез Open-Meteo 2025:** подключить кэшированный parquet/CSV почасовой погоды Якутска к `WeatherConditions`.
4. **Финальная синхронизация презентации:** вставить проверенные цифры (§5), графики `reports/charts/01..06_*.png` и скриншоты `demo_server` / `sakha_kepler_map.html` в `Кейс_1_ЭРА-ГЛОНАСС.pptx` строго по маппингу из `research/04_case_blueprint_by_criteria.md`.
