# Drift detection: false alarms and power

60 synthetic histories per product. Each cell shows the share of histories with any alert and, in brackets, with `retrain_needed`. In the first two rows nothing changed, so every alert is false.

| Scenario | Whole milk 1L | Craft beer | Printer toner | Industrial filter | Spare valve |
| --- | ---: | ---: | ---: | ---: | ---: |
| No change | 0% (0%) | 3% (0%) | 0% (0%) | 0% (0%) | 2% (0%) |
| No change, with stockouts | 0% (0%) | 3% (0%) | 0% (0%) | 2% (0%) | 2% (0%) |
| Demand +40% | 100% (100%) | 90% (80%) | 25% (17%) | 22% (10%) | 2% (2%) |
| Demand -40% | 100% (100%) | 100% (100%) | 75% (45%) | 0% (0%) | 0% (0%) |
| Lead time +60% | 78% (33%) | 87% (45%) | 90% (43%) | 72% (28%) | 88% (50%) |

Recent window: 56 days and 8 orders. Changes apply to the whole window; right after a change, fewer days have it and it is harder to see.
