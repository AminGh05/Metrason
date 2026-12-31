# Problem Statement — Proposed Enhanced Metrason Variant

While the original Metrason rules provide a clean adversarial puzzle, analyzing the game during our specification phase revealed several design opportunities highlighted in the course brief. All proposed rules are implemented as **configurable switches** in `MetrasonConfig`, so both the **original** and **proposed** rulesets coexist seamlessly in the same engine.

## Summary of Proposed Modifications

| Dimension                         | Original Rule                         | Proposed Variant (`MetrasonConfig.proposed()`)                               | Rationale                                                                                                                          |
| --------------------------------- | ------------------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| **Ground size ($N$)**             | `15` (PDF) / `13` (prototype)         | Configurable (`15` default; experiments on `5, 7, 13, 15, 19`)               | Larger bases increase horizon depth and force strategic evaluation beyond shallow search.                                          |
| **Cap count ($K$)**               | `3`                                   | Configurable (`3` default; supports odd values `3, 5`)                       | Preserves the decisive majority tension; configurable for scaling experiments.                                                     |
| **Initial cap placement**         | Purely random anywhere                | **Symmetric Challenging Placement (`symmetric_caps=True`)**                  | Eliminates unfair luck where one cap spawns on the ground or heavily favors the first player.                                      |
| **Extra termination rule**        | 3 caps or no brick moves              | Adds **Unreachable-Peak / Decisive Lead Check** & **Max Repetition Cutoff**  | Prevents meaningless garbage moves once one player mathematically locks out the peak, and prevents infinite recall/redeploy loops. |
| **Extra winner rule (tie-break)** | Highest row color only (draw if tied) | **Cap-Count Tie-Breaker** (optional **Double-Free-Cap Instant Win** flag)    | Reduces uninformative draws when both players tie on row height by rewarding cap control.                                          |
| **Extra move constraint**         | Any supported unblocked slot          | Optional **Recall Cooldown / Limited Recalls** & **Same-Color Support Mode** | Controls stalling/cycle length and explores how constraining the action space affects branching factor and strategy.               |

## Detailed Design of Each Enhancement

### 1. Ground Size & Cap Count

- `base_size: int = 15` (validated $\ge 3$).
  - Small sizes (`N = 5`, `15` total slots; `N = 6`, `21` total slots) allow us to run **exact full-depth Alpha-Beta vs. Minimax** and empirically measure pruning efficiency and optimality.
  - Standard size (`N = 15`, `120` slots) matches the PDF specification.
  - Extended size (`N = 19`, `190` slots) tests how depth-limited Alpha-Beta + ML Evaluation scales to harder horizons.
- `num_caps: int = 3` (supports any $K \ge 1$, keeping `3` as default per the instructor's recommendation against `2` or `4` in standard play).

### 2. Symmetric Challenging Initial Cap Placement (`cap_init_mode="symmetric"`)

Purely random cap placement frequently creates lopsided games (e.g., a cap sitting on row `0`, instantly handed to Player 1 on turn 1). Our **symmetric challenging** initializer enforces fairness and tactical interest:

- Never places free caps on row `0` (ground), except on tiny boards ($N \le 3$).
- Places one **center anchor cap** on the vertical symmetry axis at a mid-to-upper height:
  $$r_{\text{mid}} \in \left[\left\lfloor\frac{N}{3}\right\rfloor, \left\lfloor\frac{2N}{3}\right\rfloor\right], \quad c = \left\lfloor\frac{N - r_{\text{mid}} - 1}{2}\right\rfloor$$
- Places the remaining pair of caps **symmetrically left and right** at the same row $r_{\text{pair}} \in [1, \max(1, N - 3)]$ with mirrored columns:
  - Either both inside the pyramid at $(r_{\text{pair}}, c)$ and $(r_{\text{pair}}, (N - r_{\text{pair}} - 1) - c)$ with $c \neq \text{center}$,
  - Or (with probability $0.35$) as a symmetric margin pair on row $r_{\text{pair}}$ (one on the left margin, one on the right margin).
- Every odd extra cap (when $K > 3$) is placed on the center axis at a distinct row.

**Result:** Both players face identical geometric opportunities from turn 1, and every cap requires deliberate pyramid planning to capture.

### 3. Additional Termination Conditions

Alongside the original 3-cap win and stalemate rules:

- **Loop / Stagnation Guard (`max_no_brick_plies`):** If players perform more than `max_no_brick_plies` (default `8`) consecutive non-brick actions (`RECALL_CAP` / `PASS`), the game terminates immediately and is scored. (Guarantees finite termination in self-play and search trees!)
- **Strict-Recall Turn Cap (optional `max_recalls_per_player`):** Prevents stalling strategies where a losing player keeps cycling caps off and back onto low bricks.

### 4. Additional Winner Determination Rules

Alongside the original rules (3-cap victory, then highest-row color):

- **Tie-breaker by cap ownership (`tie_break_by_caps=True`):** If the highest occupied row contains bricks of _both_ colors:
  1. The player owning **more total caps** (`ON_BOARD + IN_RESERVE`) wins.
  2. If cap counts are equal, the player with **more bricks in the highest occupied row** wins.
  3. Only if both are equal is the game declared a **Draw**.
- **Optional Double-Free-Cap Instant Win (`allow_double_free_cap_win=False` by default, toggleable):** Directly implements the alternative variant mentioned by the instructor during the session: if a single `PLACE_BRICK` simultaneously matches an inside-pyramid `FREE` cap _and_ shares a row with a margin `FREE` cap, the player captures both and wins immediately (never triggered by redeploying a reserved cap).

### 5. Additional Move Constraints (Action Space Variants)

Implemented as optional toggles for ablation experiments:

- **`max_recalls_per_player: int | None`:** Limits how many times each player can pull a cap back into reserve (e.g., `3` in proposed mode), reducing degenerate repetition loops and shrinking the search graph.
- **`require_same_color_support: bool = False`:** Optional experimental rule mentioned by the instructor—above row 0, a player may only place a brick if at least one of its two supporting bricks matches their own color. _(Disabled by default because the instructor warned it can end games abruptly, but cleanly supported for experimentation!)_
- **`forbid_adjacent_redeploy_to_opponent: bool = False`:** Optional strategic constraint if further restricting cap usage.

## How to Run Each Variant

```python
from src.game.metrason import MetrasonConfig, MetrasonGame

# 1. Exact original rules (PDF spec: N=15, K=3, random caps)
orig_game = MetrasonGame(MetrasonConfig.original())

# 2. Proposed enhanced rules (symmetric caps, tie-breaks, recall limit)
prop_game = MetrasonGame(MetrasonConfig.proposed(base_size=15))

# 3. Small board for exact Minimax vs Alpha-Beta benchmarking
small_game = MetrasonGame(MetrasonConfig.original(base_size=5))
```
