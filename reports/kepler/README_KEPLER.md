# Kepler.gl & 3D Map Export (Sakha / Yakutia Pilot)

## Быстрый просмотр (1 клик)
- Откройте в браузере автономную 3D-карту: `sakha_kepler_map.html` (работает без Mapbox-токена: Deck.gl + CARTO Dark Matter + 3D Hexbin + тумблер «Все маршруты ALNS / 3 маршрута пилота 2027»).

## Импорт в официальный Kepler.gl (https://kepler.gl/demo)
1. Перетащите 3 файла в окно `Add Data` на https://kepler.gl/demo:
   - `kepler_demand_hexbin.csv` (датасет `sakha_demand` -> слой **Hexbin** по полю `total_kg`);
   - `kepler_routes_arcs.csv` (или `kepler_pilot_3routes.csv` для 3 пилотных маршрутов -> слой **Arc** `start_lat/lon -> end_lat/lon`);
   - `kepler_stations.csv` (датасет `sakha_stations` -> слой **Point** с цветом по `station_type`).
2. Либо загрузите преднастроенный конфиг `kepler_config.json`.

## Выделенные 3 маршрута пилота 2027 (из фактического расчёта ALNS)
- **1. Медкольцо ЦРБ (Покровск -> 4 села)** (`M`, 53.3 км, зарядок: 0, тариф: 443 ₽/кг): `POKROVSK -> TIT_EBYA -> KYSYL_YURYUYA -> KACHIKATTSY -> KERDEM -> POKROVSK`
- **2. Переправа WB/Сбер (Якутск -> НБ -> Майя)** (`M`, 95.4 км, зарядок: 0, тариф: 753 ₽/кг): `YAKUTSK -> NIZHNY_BESTYAKH -> MAYA -> YAKUTSK`
- **3. Дальнее Заречье со Swap-зарядкой (ЗС Тюнгюлю)** (`M`, 211.0 км, зарядок: 1, тариф: 1835 ₽/кг): `YAKUTSK -> MATTA -> BALYKTAKH -> CH_TYUNGYULYU -> OGORODTAKH -> SOTTINTSY -> YAKUTSK`
