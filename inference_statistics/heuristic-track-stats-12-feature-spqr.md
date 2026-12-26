# 12-Feature (SPQR) Model — PACE 2020 Heuristic Track (`heur_001`–`heur_022`)

## Aggregated Statistics

| Metric | Value |
| :--- | :--- |
| **Model / Checkpoint** | 12-feature (incl. raw `degree` + 1-cut Tarjan + 2-cut OGDF SPQR) |
| **Dataset / Slice** | PACE 2020 Heuristic Track (`heur_001`–`heur_022`, `22` graphs) |
| **Search Config** | `k = 4`, `max_expanded_states = 50,000` |
| **Matched Best-Known (`gap = 0`)** | `4 / 22` (`18.2%`) — `heur_003`, `heur_010`, `heur_013`, `heur_019` |
| **Within +1 (`gap <= 1`)** | `10 / 22` (`45.5%`) |
| **Mean Gap** | `+3.86` levels |
| **Median Gap** | `+2.5` levels |
| **Max Gap** | `+15` (`heur_008`, `football_115.gr`) |
| **Mean Ratio (Found / Best-Known)** | `1.121x` (`+12.1%`) |
| **Median Ratio (Found / Best-Known)** | `1.090x` (`+9.0%`) |
| **Sum Ratio ($\sum \text{Found} / \sum \text{Best-Known}$)** | `1.130x` (`737 / 652`) |
| **Best Ratio** | `1.000x` |
| **Worst Ratio** | `1.368x` (`heur_021`, `ob2-Lpr-a-04.txt.gr`) |
| **Mean Runtime** | `618.0 s` (\~`10.3 min` / graph) |
| **Min / Max Runtime** | `321.12 s` (`heur_010`) / `1,080.30 s` (`heur_022`) |
| **Mean Throughput** | `~12.4 ms` / expanded state |
| **Budget Cap Hit** | `22 / 22` graphs (`states = 50,000` on all) |
| **Budget Fallbacks (min / max)** | `55` (`heur_003`) / `4,299` (`heur_002`) |
| **Cache Hits (min / max)** | `318,418` (`heur_008`) / `692,414` (`heur_014`) |

## Compact Summary Row

```text
12-feat SPQR | heur_001–022 | k=4, 50k | 4/22 (18.2%) exact | 10/22 (45.5%) <=+1 | Mean gap: +3.86 | Median gap: +2.5 | Max gap: +15 | Mean ratio: 1.121x | Sum ratio: 1.130x | Mean time: 618.0s
```