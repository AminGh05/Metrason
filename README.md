# Metrason — Adversarial AI Project

Final project for the **Artificial Intelligence** course. Implements the competitive two-player pyramid-building game **Metrason** with a clean, textbook-faithful separation between the **Simulation Environment (`Env`)**, **Game Rules (`Game`)**, **Independent Agents & Game-Agnostic Search (`Agent` + `Alpha-Beta`)**, **ML-Learned Evaluation Functions**, **Performance Benchmarks**, and an **Interactive GUI/CLI Demo**.

## Deliverables Checklist Mapping

| Course Deliverable                                     | Repository Path                                                                                                                                                          |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Original Problem Statement (PDF + Lecture)             | [`docs/01_problem_statement_original.md`](docs/01_problem_statement_original.md)                                                                                         |
| Proposed Enhanced Variant & Rationale                  | [`docs/02_problem_statement_proposed.md`](docs/02_problem_statement_proposed.md)                                                                                         |
| Abstract `Game` & `MetrasonGame` Rules                 | [`src/game/base.py`](src/game/base.py), [`src/game/metrason.py`](src/game/metrason.py)                                                                                   |
| Simulation Environment (`Env`)                         | [`src/env/environment.py`](src/env/environment.py)                                                                                                                       |
| Independent `Agent` Class & Textbook Alpha-Beta Search | [`src/agents/base.py`](src/agents/base.py), [`src/agents/search.py`](src/agents/search.py), [`src/agents/players.py`](src/agents/players.py)                             |
| ML Value Function Learning (Ridge, RF, HistGBR, MLP)   | [`src/ml/generate_data.py`](src/ml/generate_data.py), [`src/ml/train_eval.py`](src/ml/train_eval.py), [`src/ml/evaluator.py`](src/ml/evaluator.py), [`models/`](models/) |
| ML Evaluation Design Documentation                     | [`docs/03_ml_eval_design.md`](docs/03_ml_eval_design.md)                                                                                                                 |
| Evaluation Metrics & Benchmark Suite                   | [`src/evaluation/benchmark.py`](src/evaluation/benchmark.py), [`scripts/run_benchmarks.py`](scripts/run_benchmarks.py), [`results/`](results/)                           |
| Execution & Performance Report                         | [`docs/04_performance_report.md`](docs/04_performance_report.md)                                                                                                         |
| Mandatory Interactive Demo (GUI & CLI)                 | [`scripts/run_demo.py`](scripts/run_demo.py), [`src/ui/gui_app.py`](src/ui/gui_app.py), [`src/ui/cli_demo.py`](src/ui/cli_demo.py)                                       |
| Setup & Run Scripts                                    | [`scripts/setup.ps1`](scripts/setup.ps1), [`scripts/setup.sh`](scripts/setup.sh), [`requirements.txt`](requirements.txt)                                                 |
| Full LLM Chat History                                  | [`docs/chat_history/`](docs/chat_history/README.md)                                                                                                                      |

## Architecture Overview

```text
  MetrasonEnv (src/env/)  ──calls──▶  Agent.select_action(game, state) (src/agents/)
         │                                          │
         ▼                                          ▼
  MetrasonGame (src/game/)   ◀──uses only──  Game (abstract AIMA interface)
                                                    ▲
                                                    │
                              minimax_search / alpha_beta_search (zero game imports!)
```

- **Strict abstraction:** `src/agents/search.py` contains **zero Metrason imports** and passes exact equivalence tests on both **Tic-Tac-Toe** and **Metrason**.
- **Independent agents:** Agents hold no reference to `MetrasonEnv`.
- **Two rulesets in one engine:** Toggle seamlessly between `MetrasonConfig.original()` (exact PDF specification) and `MetrasonConfig.proposed()` (symmetric caps, cap tie-breaks, recall limit).

## Quick Start

### 1. Install Dependencies

```powershell
# Windows (PowerShell)
./scripts/setup.ps1
```

```bash
# Linux / macOS
bash scripts/setup.sh
```

Or manually: `pip install -r requirements.txt`.

### 2. Run the Unit Tests

```bash
python -m unittest discover -s tests -v
```

_(Verifies stacking, cap blocking, capture priority, recall/redeploy, endgame pass, symmetric init, Tic-Tac-Toe Alpha-Beta abstraction, Env episodes, and ML pipeline.)_

### 3. Launch the Interactive Demo

**Desktop GUI (Tkinter + Pillow, using extracted Metrason sprites):**

```bash
python scripts/run_demo.py --ui gui
```

Supports **Human vs. AI**, **AI vs. AI**, selectable **Heuristic / ML-Ridge / ML-Best / Greedy / Random**, search depth `1–3`, **Proposed vs. Original** rules, clickable brick slots, clicking your own cap to recall it, reserved-cap deployment, and endgame `PASS`.

**Terminal CLI Demo:**

```bash
# Alpha-Beta vs. Greedy
python scripts/run_demo.py --ui cli --mode ab-vs-greedy --ruleset proposed --base-size 15 --depth 2

# Alpha-Beta vs. Random
python scripts/run_demo.py --ui cli --mode ab-vs-random --base-size 9 --depth 2 --seed 7

# Human vs. Alpha-Beta (ML-Ridge evaluator)
python scripts/run_demo.py --ui cli --mode human-vs-ab --ai ab-ml --model models/ridge_eval.joblib
```

### 4. Reproduce ML Training & Benchmarks

```bash
# Generate 800 self-play episodes & train Ridge, RandomForest, HistGBR, and MLP
python scripts/run_ml_pipeline.py --episodes 800 --base-size 15 --mode both --sample-every 2 --seed 42

# Run pruning, scaling, tournament, and ruleset-comparison benchmarks
python scripts/run_benchmarks.py --games 20 --ruleset-games 100 --base-size 15
```

---

## Key Results at a Glance

- **Alpha-Beta Pruning:** **69.8%** node reduction on Tic-Tac-Toe and **57.8%** on Metrason `N=4` with move ordering (exact same minimax value).
- **Tournament (`N=15`, balanced colors):**
  - `AB(d2, ML-Ridge)` vs. `Greedy`: **20–0 (100%)** in **2.16 ms/move**
  - `AB(d2, Heuristic)` vs. `Greedy`: **20–0 (100%)** in **1.71 ms/move**
  - `AB(d2, ML-Ridge)` vs. `AB(d2, Heuristic)`: **12–4 (75.0% win rate)**
  - `AB(d2, ML-MLP)` vs. `AB(d2, Heuristic)`: **8–4 (66.7% win rate)**
- **Proposed vs. Original Rules (100 Greedy-vs-Greedy games):** Draw rate dropped from **16.0% → 0.0%**, 1st-player win balance improved **54.0% → 52.0%**, and 3-cap endings rose **3.0% → 20.0%**.

See [`docs/04_performance_report.md`](docs/04_performance_report.md) for full tables and charts.
