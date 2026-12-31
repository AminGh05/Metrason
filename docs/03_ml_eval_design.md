# Machine Learning Evaluation Function Design

This document describes the design, data pipeline, feature engineering, model training, and offline evaluation of the learned value function $V_\theta(s, p) \approx \mathbb{E}[\text{outcome} \mid s, p] \in [-1, +1]$ used inside depth-limited Alpha-Beta search.

## 1. Motivation

For a standard Metrason wall base of $N = 15$, there are:
$$\frac{15 \times 16}{2} = 120\text{ brick slots}$$
Even with cap blocking shrinking the wall, full-depth search from move 0 is computationally infeasible. Depth-limited Alpha-Beta search (`alpha_beta_cutoff_search`) resolves this by cutting off recursion at depth $d$ and evaluating non-terminal leaf states using a pluggable `eval_fn(game, state, player)`.

Alongside a hand-crafted heuristic (`src/agents/heuristics.py`), we learn data-driven evaluation models directly from self-play games.

## 2. Self-Play Data Generation (`src/ml/generate_data.py`)

We generate **800 self-play episodes** on $N = 15$ mixing both the **original** (random caps) and **proposed** (symmetric caps + tie-break) rulesets (`--mode both`), sampled every 2 plies across four diverse matchups:

| Matchup                             | Sampling Share | Episodes | Purpose                                                     |
| ----------------------------------- | -------------: | -------: | ----------------------------------------------------------- |
| `rand_vs_rand`                      |            25% |      193 | Broad state-space coverage & unexpected cap captures        |
| `rand_vs_greedy`                    |            25% |      205 | Asymmetric skill; teaches advantage of height & cap control |
| `eps_vs_eps` ($\varepsilon = 0.30$) |            35% |      276 | Balanced noisy tactical play across midgame & endgame       |
| `greedy_vs_greedy`                  |            15% |      126 | High-row contested endgames & tight cap races               |

### Exact Color Symmetry & Zero Bias

Every sampled non-terminal state $s$ is emitted **twice**:

- once from `ORANGE`'s perspective labeled with $u(s_T, \text{ORANGE}) \in \{-1, 0, +1\}$,
- once from `PINK`'s perspective labeled with $u(s_T, \text{PINK}) = -u(s_T, \text{ORANGE})$.

Total dataset: **73,084 rows** across **800 episodes**, with exact empirical mean target `outcome_mean = 0.00000`.

### Leakage-Free Train/Test Split

States from the same game episode are strongly correlated. To prevent optimistic data leakage, we split **by `episode_id`** using `GroupShuffleSplit(test_size=0.20)`:

- Training set: **58,494 rows** (640 episodes)
- Test set: **14,590 rows** (160 completely unseen episodes)

## 3. Feature Engineering (21 Features)

All features are computed purely from `(game, state, player)` relative to `player` (never hardcoded to Orange or Pink) and normalized to compact ranges:

| Group                    | Features                                                                                                  | Domain Intuition                                                                                    |
| ------------------------ | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| **Height & Peak**        | `height_diff_norm`, `my_max_height_norm`, `opp_max_height_norm`, `top_row_balance`                        | Primary non-cap win condition depends on sole ownership of the highest occupied row.                |
| **Cap Control**          | `cap_diff_norm`, `my_caps_norm`, `opp_caps_norm`, `free_caps_norm`, `my_reserve_norm`, `opp_reserve_norm` | Owning 3 caps ends the game immediately; caps also break ties in the proposed ruleset.              |
| **Cap Geometry**         | `my_onboard_cap_avg_h`, `opp_onboard_cap_avg_h`, `free_cap_hits_norm`, `my_dist_to_free_cap_norm`         | Low caps can stall your own pyramid; immediate capture opportunities strongly shift tempo.          |
| **Threats & Tempo**      | `my_cap_win_threat`, `opp_cap_win_threat`, `to_move_is_me`, `ply_progress`                                | Being at 2/3 caps with free caps remaining creates lethal threats; side-to-move carries initiative. |
| **Structure / Mobility** | `brick_diff_norm`, `legal_slots_norm`, `high_slots_norm`                                                  | Wall mass and available high placements reflect tactical flexibility.                               |

## 4. Models Trained & Hyperparameters (`src/ml/train_eval.py`)

We trained four regression families on the exact same episode-grouped split:

1. **Linear Baseline — `Ridge` (`alpha=10.0`):** Wrapped with `StandardScaler`. Fast, interpretable, and explicitly optimized with an analytical dot-product fast-path in `MLEvaluator` for low-latency tree search.
2. **Bagged Trees — `RandomForestRegressor`:** `n_estimators=120, max_depth=12, min_samples_leaf=8`. Captures non-linear feature interactions without scaling.
3. **Boosted Trees — `HistGradientBoostingRegressor`:** `max_iter=200, max_depth=6, learning_rate=0.06, l2_regularization=1.0`. Strong tabular learner.
4. **Neural Network — `MLPRegressor`:** `StandardScaler` + two hidden layers `(64, 32)` with ReLU activation, L2 `alpha=0.01`, `early_stopping=True`.

## 5. Offline Evaluation Results (Test Split: 14,590 Unseen States)

| Model              |       MAE ↓ |      RMSE ↓ |     $R^2$ ↑ | Sign Accuracy ↑ | Inference (ms / 1k rows) | Train Time (s) |
| ------------------ | ----------: | ----------: | ----------: | --------------: | -----------------------: | -------------: |
| **HistGBR**        |     0.81035 | **0.89309** | **0.11004** |     **0.62489** |                   1.9071 |          1.646 |
| **Ridge (Linear)** |     0.83049 |     0.89809 |     0.10005 |         0.61303 |               **0.0694** |      **0.020** |
| **RandomForest**   |     0.81111 |     0.90496 |     0.08623 |         0.62313 |                   2.6265 |          0.992 |
| **MLP (64, 32)**   | **0.80968** |     0.91545 |     0.06492 |         0.62053 |                   0.2869 |          6.230 |

### Key Analytical Observations

- **Why RMSE $\approx 0.89$?** Because targets are binary terminal outcomes `{-1, +1}` averaged over noisy early-game states (plies 1–20 of a ~90-ply game). Even a strong evaluator cannot predict the winner with high certainty from an almost empty board—which matches classic game-value regression literature.
- **Accuracy vs. Speed Trade-off:** `HistGBR` achieves the lowest RMSE (`0.893`) and highest sign accuracy (`62.49%`). However, `Ridge` trails by only `0.005` RMSE while running **~27× faster** in batch inference (and even faster via our single-state numpy fast-path in `MLEvaluator`), making it ideal for deeper Alpha-Beta search!
- **Interpreting Learned Ridge Weights:**
  - `height_diff_norm` (`+0.187`): strongest single positive predictor of victory.
  - `to_move_is_me` (`+0.142`): side-to-move tempo provides a meaningful edge.
  - `cap_diff_norm` (`+0.121`), `my_caps_norm` (`+0.083`), `opp_caps_norm` (`-0.085`): confirms cap control strongly predicts wins.
  - `brick_diff_norm` (`+0.083`): reflects overall board presence supporting upper rows.
  - `my_reserve_norm` (`-0.020`): interesting self-play insight — recalling a cap to reserve costs a full turn of tempo, which slightly hurts win probability unless strategically necessary.

_(Charts saved in `results/ml_model_comparison.png`, `results/ml_feature_weights.png`, and `results/ml_calibration.png`.)_

## 6. Integration Into Alpha-Beta Search (`src/ml/evaluator.py`)

`MLEvaluator` wraps any saved `.joblib` model:

1. If `game.is_terminal(state)` is `True`, it returns the **exact** `game.utility(state, player)` $\in \{-1.0, 0.0, +1.0\}$.
2. Otherwise, it predicts the regression score and clips it strictly to $[-0.95, +0.95]$, guaranteeing that a proven forced win (`+1.0`) is always strictly preferred over any estimated non-terminal state.

## 7. Possible Future Improvements

- **Iterative bootstrapping (DAgger / AlphaZero-lite):** Re-train the value model on games played by Alpha-Beta itself instead of Random/Greedy rollouts.
- **Stage-aware features:** Separate models for early-game vs. endgame states or richer pyramid-blocking geometry features (e.g., exact count of dead/unbuildable cells caused by caps).
- **Convolutional/GNN value net:** Encode the triangular grid directly as a spatial tensor for a PyTorch/Keras CNN when scaling to larger bases ($N \ge 19$).
