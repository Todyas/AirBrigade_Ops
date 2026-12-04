# HF-EVRP-PC-L Benchmark Results (Yakutia Pilot, seed=42)

## 1. 4-Solver Comparison
| solver | cost_per_kg | total_km | load_factor_pct | backhaul_pct | net_benefit_rub | planned_net_benefit_rub | served_orders_pct | energy_feasible_pct | runtime_ms | total_routes | total_charges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Naive Point-to-Point | 7382.87 | 5992.19 | 23.39 | 35.15 | -211857.91 | -1282467.03 | 100.00 | 53.85 | 3.62 | 39 | 0 |
| Greedy Stacking | 6268.17 | 4900.42 | 29.21 | 35.15 | -234637.79 | -965935.38 | 100.00 | 19.05 | 4.65 | 21 | 0 |
| Classic Distance VRP | 3569.78 | 2529.92 | 45.18 | 34.96 | 174191.24 | -174670.02 | 89.74 | 42.86 | 30.28 | 14 | 0 |
| HF-EVRP-PC-L (ALNS) | 1611.74 | 899.33 | 68.84 | 35.93 | 280001.56 | 280001.56 | 51.28 | 100.00 | 1712.36 | 6 | 3 |

## 2. Optimality Gap (ALNS vs Exact Branch-and-Bound, 8-Node Hangalassky Cluster)
- Exact Net Benefit: **61,325.65 RUB** (9499.99 ms)
- ALNS Net Benefit: **61,325.65 RUB** (302.04 ms)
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

## 5. Sensitivity Analysis — Number of Enabled Chargers (-20C, S+M+L Fleet)
| num_chargers | cost_per_kg | net_benefit_rub | served_orders_pct | total_charges | total_km |
| --- | --- | --- | --- | --- | --- |
| 0 | 1012.56 | 172100.88 | 38.46 | 0 | 358.50 |
| 1 | 892.83 | 166135.66 | 28.21 | 0 | 363.48 |
| 3 | 983.32 | 181852.77 | 38.46 | 2 | 511.47 |
| 5 | 1275.46 | 183681.02 | 41.03 | 3 | 723.04 |

## 6. Direct Comparison: With vs Without Chargers (2027 S+M Pilot Fleet)
| season | temp_c | num_chargers | cost_per_kg | net_benefit_rub | served_orders_pct | total_charges | total_km | total_routes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| offseason_ice_drift | -10.00 | 0 | 1088.32 | 254723.06 | 33.33 | 0 | 502.66 | 5 |
| offseason_ice_drift | -10.00 | 1 | 1072.71 | 253770.63 | 38.46 | 1 | 532.21 | 5 |
| offseason_ice_drift | -10.00 | 3 | 1154.31 | 286985.62 | 41.03 | 2 | 627.43 | 5 |
| offseason_ice_drift | -10.00 | 5 | 1295.92 | 327203.59 | 51.28 | 4 | 873.41 | 6 |
| winter_cold | -20.00 | 0 | 672.44 | 162378.66 | 25.64 | 0 | 258.54 | 3 |
| winter_cold | -20.00 | 1 | 672.44 | 162378.66 | 25.64 | 0 | 258.54 | 3 |
| winter_cold | -20.00 | 3 | 1092.48 | 171743.12 | 41.03 | 2 | 588.67 | 5 |
| winter_cold | -20.00 | 5 | 951.93 | 192196.33 | 38.46 | 2 | 505.80 | 4 |

## 7. Station Unit Economics (CAPEX 4.0M RUB/station, OPEX 150k RUB/mo/station [Assumption])
| num_chargers | capex_mln_rub | opex_k_rub_month | pilot_benefit_k_rub_month | net_cashflow_k_rub_month | payback_pilot_months | payback_2x_scale_months | served_orders_pct | cost_per_kg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00 | 0.00 | 1018.90 | 1018.90 | 0.00 | 0.00 | 33.33 | 1088.32 |
| 1 | 4.00 | 150.00 | 1015.10 | 865.10 | 4.60 | 2.10 | 38.46 | 1072.71 |
| 3 | 12.00 | 450.00 | 1147.90 | 697.90 | 17.20 | 6.50 | 41.03 | 1154.31 |
| 5 | 20.00 | 750.00 | 1308.80 | 558.80 | 35.80 | 10.70 | 51.28 | 1295.92 |
