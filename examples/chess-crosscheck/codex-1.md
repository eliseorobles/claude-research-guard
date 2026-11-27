E1’s `MOVE TYPES` summary disagrees with the move annotations in three categories. Both totals are 126, so a grand-total check alone would miss the discrepancies.

| Category | Printed | Recounted | Difference (recounted − printed) |
|---|---:|---:|---:|
| Developing | 14 | 12 | −2 |
| Attacking | 33 | 33 | 0 |
| Defending | 18 | 19 | +1 |
| Prophylactic | 3 | 3 | 0 |
| Improving | 32 | 32 | 0 |
| Trading | 26 | 27 | +1 |
| **Total** | **126** | **126** | **0** |

I counted one purpose label per annotated half-move for both White and Black, from `1. d4` through `63... g3+` (E1, lines 18–80). The label is the word immediately before `was:`. I counted it as written, regardless of the move notation or whether the evaluation was numeric or a mate score. The printed counts are on E1, lines 83–89.

The smallest local test is to extract the purpose labels from those 63 move lines, assert two labels per line, and compare each of the six category counts with the printed summary. The developing, defending, and trading comparisons should fail on E1. This checks the missing per-category control without requiring a chess engine.

E1 establishes the exact counts and the discrepancy in the returned game. It contains no pre-edit output or generator code, so it cannot establish whether the forward edit introduced the discrepancy or how it arose.