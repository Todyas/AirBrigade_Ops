# HF-EVRP-PC-L Benchmark Results (Yakutia Pilot, seed=42)

## 1. 4-Solver Comparison
| solver | cost_per_kg | total_km | load_factor_pct | backhaul_pct | net_benefit_rub | planned_net_benefit_rub | served_orders_pct | energy_feasible_pct | runtime_ms | total_routes | total_charges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Point-to-Point | 7382.87 | 5992.19 | 23.39 | 35.15 | -211857.91 | -1282467.03 | 100.00 | 53.85 | 7.18 | 39 | 0 |
| Greedy Stacking | 6268.17 | 4900.42 | 29.21 | 35.15 | -234637.79 | -965935.38 | 100.00 | 19.05 | 3.80 | 21 | 0 |
| Classic Distance VRP | 3569.78 | 2529.92 | 45.18 | 34.96 | 174191.24 | -174670.02 | 89.74 | 42.86 | 27.38 | 14 | 0 |
| HF-EVRP-PC-L (ALNS) | 1611.74 | 899.33 | 68.84 | 35.93 | 280001.56 | 280001.56 | 51.28 | 100.00 | 1515.55 | 6 | 3 |

## 2. Optimality Gap (ALNS vs Exact Branch-and-Bound, 8-Node Hangalassky Cluster)
- Exact Net Benefit: **61,325.65 RUB** (8102.07 ms)
- ALNS Net Benefit: **61,325.65 RUB** (329.43 ms)
- **Optimality Gap: 0.000%**

## 3. Ablation Study
| stage | cost_per_kg | net_benefit_rub | load_factor_pct | backhaul_pct | total_km | served_orders_pct | energy_feasible_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Pendulums | 9978.30 | -289079.05 | 23.39 | 0.00 | 5992.19 | 100.00 | 53.85 |
| 2. + Stacking | 8471.72 | -249513.69 | 29.21 | 0.00 | 4900.42 | 100.00 | 19.05 |
| 3. + Rings & Weight-Order | 3454.95 | -49631.39 | 34.60 | 0.00 | 1362.39 | 79.49 | 100.00 |
| 4. + Chargers & Backhaul | 2924.72 | -23104.39 | 37.97 | 35.01 | 1729.79 | 84.62 | 100.00 |
| 5. + Economic Filter (Full) | 1611.74 | 280001.56 | 68.84 | 35.93 | 899.33 | 51.28 | 100.00 |

## 4. Sensitivity Analysis — Ambient Temperature
| temp_c | alns_cost_per_kg | alns_net_benefit_rub | alns_served_pct | alns_energy_feasible_pct | alns_charges | classic_energy_feasible_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 15 | 1325.29 | 125918.33 | 53.85 | 100.00 | 2 | 50.00 |
| 0 | 1325.29 | 125918.33 | 53.85 | 100.00 | 2 | 50.00 |
| -15 | 1591.76 | 287509.31 | 48.72 | 100.00 | 2 | 42.86 |
| -25 | 672.44 | 162378.66 | 25.64 | 100.00 | 0 | 35.71 |
| -35 | 780.81 | 165357.29 | 25.64 | 100.00 | 2 | 21.43 |

## 5. Sensitivity Analysis — Number of Enabled Chargers (-20C)
| num_chargers | cost_per_kg | net_benefit_rub | served_orders_pct | total_charges | total_km |
| --- | --- | --- | --- | --- | --- |
| 1 | 892.83 | 166135.66 | 28.21 | 0 | 363.48 |
| 3 | 983.32 | 181852.77 | 38.46 | 2 | 511.47 |
| 5 | 1275.46 | 183681.02 | 41.03 | 3 | 723.04 |
