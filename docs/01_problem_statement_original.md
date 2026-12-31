# Problem Statement — Original Metrason

This document formally specifies the **original rules** of **Metrason**, synthesized from the official document. Prototype defects present in the incomplete Construct 3 demo (`Metrason_pr.c3p`) are explicitly resolved below.

## 1. Overview

Metrason is a **two-player, deterministic (after random initialization), perfect-information, turn-based, competitive** game.

- **Players:** `ORANGE` (`O`, Player 0) and `PINK` (`P`, Player 1). Each player has an **unlimited supply of bricks**.
- **Starting player:** Chosen randomly at game start (the prototype hardcoded Orange; we fix this).
- **Goal:** Win either by **capturing all 3 caps**, or by having the **sole brick(s) in the highest occupied row** when no further brick placements are possible.

## 2. Board Representation & Coordinate System

The ground holds a horizontal row of $N$ bricks side by side.

- **Default base size (PDF):** $N = 15$ (note: the Construct 3 prototype used $N = 13$).
- Because bricks follow a masonry half-overlap rule, the maximum buildable structure is a triangular pyramid of $N$ rows:
  - Row index $r \in \{0, 1, \dots, N - 1\}$, where $r = 0$ is the ground and **height score** is $r + 1 \in \{1, \dots, N\}$.
  - Column index $c \in \{0, 1, \dots, N - r - 1\}$ within row $r$.
  - Total slots inside the potential pyramid:
    $$\sum_{r=0}^{N-1} (N - r) = \frac{N(N + 1)}{2}$$
    For $N = 15$, there are $120$ total brick slots. For $N = 13$, there are $91$ slots.

### Support (Masonry) Rule

- On the ground ($r = 0$): any unoccupied slot $(0, c)$ is supported.
- Above the ground ($r > 0$): slot $(r, c)$ is supported **if and only if** both $(r - 1, c)$ and $(r - 1, c + 1)$ are occupied by bricks, **and neither of those two support bricks currently carries a cap**.

## 3. Caps (کلاه‌ها)

There are exactly **$K = 3$ caps** in the game. At the start of the game, the board has zero bricks and all 3 caps are **free (unowned)**, suspended at random coordinates in the sky.

Each cap is in exactly one of three states:

1. **`FREE`** — unowned, floating either:
   - **Inside the potential pyramid:** located at a valid coordinate $(r, c)$ with $0 \le r < N$ and $0 \le c < N - r$.
   - **In the pyramid margin (outside):** located at a row $r$ with $0 \le r < N$ outside the pyramid boundary (no horizontal match required).
2. **`ON_BOARD`** — owned by `ORANGE` or `PINK`, resting on top of a brick at $(r, c)$.
3. **`IN_RESERVE`** — owned by `ORANGE` or `PINK`, held off-board in that player's reserve, ready to be redeployed with a future brick placement.

**One-cap-per-brick invariant:** At most **one cap** may occupy any brick at any time.  
_(The instructor explicitly noted that allowing two caps to land on a single brick in the Construct 3 prototype was a bug.)_

## 4. Legal Actions (Turn Structure)

On each turn, a player chooses **exactly one** of the following action types:

1. **`PLACE_BRICK(r, c)`** — Place a new brick of the player's color on an unoccupied, legal slot $(r, c)$.
2. **`RECALL_CAP(r, c)`** — Pick up one of the **player's own** caps currently `ON_BOARD` at $(r, c)$ and move it to the player's `IN_RESERVE`. The brick underneath remains on the wall.
3. **`PLACE_WITH_CAP(r, c)`** — Place a new brick on an unoccupied, legal slot $(r, c)$ **together with** deploying one of the player's `IN_RESERVE` caps onto that new brick.
   - To preserve the one-cap-per-brick invariant, a reserved cap cannot be deployed onto a slot that would simultaneously capture a `FREE` cap.
4. **`PASS`** _(Endgame only)_ — Available **only** when the player has no legal `PLACE_BRICK` (or `PLACE_WITH_CAP`) action. If the player chooses to pass, the game terminates immediately and is scored by highest row.

### Cap Blocking Effect

While a cap sits on brick $(r, c)$:

- Placing a new brick in the adjacent **left** slot $(r, c - 1)$ is forbidden.
- Placing a new brick in the adjacent **right** slot $(r, c + 1)$ is forbidden.
- Consequently, brick $(r, c)$ **cannot** serve as support for any brick in row $r + 1$ while capped.

_(Note: If an adjacent slot was already occupied before the cap arrived, that existing brick remains; the cap still directly prevents placing new bricks on row $r + 1$ using $(r, c)$ as support.)_

## 5. Free Cap Capture Rules

When a player executes `PLACE_BRICK(r, c)`:

1. **Inside-pyramid free cap:** If a `FREE` cap is located at the exact coordinate $(r, c)$, it is captured, becomes owned by the current player, and rests `ON_BOARD` at $(r, c)$.
2. **Margin free cap:** Otherwise, if one or more `FREE` caps lie in the pyramid margin on the same row $r$, the cap is captured (the first available if multiple share a row), becomes owned by the current player, and rests `ON_BOARD` at $(r, c)$.
3. **Simultaneous priority rule:** If the placed brick matches an inside-pyramid free cap at $(r, c)$ **and** there is also a margin free cap on row $r$, **only** the inside-pyramid cap at $(r, c)$ is captured. The margin cap remains `FREE` in its previous position.

## 6. Termination Conditions & Winner Determination

The game ends in either of two ways:

1. **Immediate 3-Cap Victory:** The instant any player owns all 3 caps (sum of `ON_BOARD` + `IN_RESERVE` owned by that player equals 3), the game ends immediately and that player wins.
2. **No Legal Brick Placement (Stalemate / Wall Blocked):**
   - If the player whose turn it is has **no legal brick placement**:
     - If they have no `ON_BOARD` cap of their own, the game terminates immediately.
     - If they **do** have at least one `ON_BOARD` cap of their own:
       - If they are already strictly winning on height (temporary winner check), they may choose **`PASS`** to end the game and claim victory immediately.
       - Otherwise (or voluntarily), they may choose **`RECALL_CAP(r, c)`** to lift one of their caps into reserve, passing the turn to the opponent so brick-laying may continue.
   - _(Safeguard for automated agents: a maximum consecutive non-brick-placement / repetition limit prevents infinite recall–redeploy–pass cycles.)_

### Scoring When Ending by Inability to Build

Inspect the **highest occupied row** $r_{\max}$:

- Contains **only `ORANGE` bricks** → `ORANGE` wins (`+1` for Orange, `-1` for Pink).
- Contains **only `PINK` bricks** → `PINK` wins (`+1` for Pink, `-1` for Orange).
- Contains **both `ORANGE` and `PINK` bricks** → **Draw** (`0`).

_(Note: In the original rules, owning 2 caps vs. 1 cap does NOT break ties on height; only the colors in $r_{\max}$ determine the outcome.)_

## 7. Key Differences from the Construct 3 Prototype

| Aspect                | Construct 3 Prototype (`Metrason_pr.c3p`) | Formal Specification (This Project)                   |
| --------------------- | ----------------------------------------- | ----------------------------------------------------- |
| Wall base size ($N$)  | 13 bricks                                 | 15 bricks (configurable)                              |
| Starting player       | Always Orange                             | Randomized (`ORANGE` or `PINK`)                       |
| Two caps on one brick | Buggy: allowed both to attach             | Fixed: strictly max 1 cap per brick                   |
| Control               | Single human plays both sides             | Clean `Env` + independent `Agent` interface           |
| Endgame detection     | Missing / broken                          | Fully implemented (3-cap, stalemate, recall vs. pass) |
| Game-end loop guard   | None                                      | Repetition / consecutive non-placement cap            |
