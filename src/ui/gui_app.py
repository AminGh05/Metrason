"""Desktop Tkinter + Pillow GUI demo for Metrason.

Reuses the extracted visual sprites from ``Metrason_pr.c3p`` (when present in
``assets/``) with clean vector fallbacks. Supports Human vs. AI and AI vs. AI
modes with clickable legal slots, recall/deploy cap controls, and live search
telemetry.
"""

from __future__ import annotations

import os
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional

from PIL import Image, ImageTk

from src.agents.heuristics import heuristic_eval
from src.agents.players import AlphaBetaAgent, GreedyAgent, RandomAgent
from src.env.environment import MetrasonEnv
from src.game.metrason import (
    Action,
    ActionType,
    CapStatus,
    MetrasonConfig,
    MetrasonGame,
    MetrasonState,
    Player,
)
from src.ml.evaluator import MLEvaluator


ASSETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "assets"))


class MetrasonGUI:
    """Interactive desktop GUI for playing and demonstrating Metrason."""

    CANVAS_W = 1040
    CANVAS_H = 560

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Metrason AI — Interactive Demo")
        self.root.geometry("1120x740")
        self.root.minsize(960, 660)

        self.mode_var = tk.StringVar(value="Human (Orange) vs AI (Pink)")
        self.ai_var = tk.StringVar(value="Alpha-Beta (Heuristic)")
        self.depth_var = tk.IntVar(value=2)
        self.ruleset_var = tk.StringVar(value="Proposed (Symmetric)")
        self.base_var = tk.IntVar(value=15)
        self.deploy_cap_var = tk.BooleanVar(value=False)

        self.game: Optional[MetrasonGame] = None
        self.env: Optional[MetrasonEnv] = None
        self.state: Optional[MetrasonState] = None
        self.ai_agents: dict[Player, object] = {}
        self.human_players: set[Player] = {Player.ORANGE}
        self._busy = False
        self._game_id = 0
        self._auto_ai_job: Optional[str] = None
        self._slot_hitboxes: list[tuple[float, float, float, float, int, int]] = []
        self._cap_hitboxes: list[tuple[float, float, float, float, int, int]] = []
        self._images_cache: dict[tuple[str, int, int], ImageTk.PhotoImage] = {}
        self._raw_images: dict[str, Image.Image] = {}
        self._load_raw_sprites()

        self._build_ui()
        self.new_game()

    def _load_raw_sprites(self) -> None:
        files = {
            "bg": "horizon_bg.png",
            "ground": "ground_bg.png",
            "orange": "brick_orange.png",
            "pink": "brick_pink.png",
            "cap": "cap_paper.png",
        }
        for key, fname in files.items():
            path = os.path.join(ASSETS_DIR, fname)
            if os.path.exists(path):
                try:
                    self._raw_images[key] = Image.open(path).convert("RGBA")
                except Exception:
                    pass

    def _get_sprite(self, key: str, w: int, h: int) -> Optional[ImageTk.PhotoImage]:
        if key not in self._raw_images or w <= 0 or h <= 0:
            return None
        cache_key = (key, w, h)
        if cache_key not in self._images_cache:
            resized = self._raw_images[key].resize((w, h), Image.Resampling.LANCZOS)
            self._images_cache[cache_key] = ImageTk.PhotoImage(resized)
        return self._images_cache[cache_key]

    def _build_ui(self) -> None:
        # Controls bar
        ctrl = ttk.Frame(self.root, padding=8)
        ctrl.pack(fill=tk.X)

        ttk.Label(ctrl, text="Mode:").grid(row=0, column=0, padx=3)
        ttk.Combobox(
            ctrl,
            textvariable=self.mode_var,
            state="readonly",
            width=26,
            values=[
                "Human (Orange) vs AI (Pink)",
                "Human (Pink) vs AI (Orange)",
                "AI vs AI (Auto)",
            ],
        ).grid(row=0, column=1, padx=4)

        ttk.Label(ctrl, text="AI:").grid(row=0, column=2, padx=3)
        ttk.Combobox(
            ctrl,
            textvariable=self.ai_var,
            state="readonly",
            width=22,
            values=[
                "Alpha-Beta (Heuristic)",
                "Alpha-Beta (ML-Ridge)",
                "Alpha-Beta (ML-Best)",
                "Greedy",
                "Random",
            ],
        ).grid(row=0, column=3, padx=4)

        ttk.Label(ctrl, text="Depth:").grid(row=0, column=4, padx=3)
        ttk.Spinbox(ctrl, from_=1, to=3, width=3, textvariable=self.depth_var).grid(row=0, column=5, padx=4)

        ttk.Label(ctrl, text="Rules:").grid(row=0, column=6, padx=3)
        ttk.Combobox(
            ctrl,
            textvariable=self.ruleset_var,
            state="readonly",
            width=19,
            values=["Proposed (Symmetric)", "Original (Random)"],
        ).grid(row=0, column=7, padx=4)

        ttk.Label(ctrl, text="Base:").grid(row=0, column=8, padx=3)
        ttk.Combobox(ctrl, textvariable=self.base_var, state="readonly", width=4, values=[9, 13, 15]).grid(
            row=0, column=9, padx=4
        )

        ttk.Button(ctrl, text="New Game", command=self.new_game).grid(row=0, column=10, padx=8)

        # HUD bar
        hud = ttk.Frame(self.root, padding=(12, 4))
        hud.pack(fill=tk.X)
        self.orange_hud = tk.Label(hud, text="Orange: H=0 | Caps=0 (Res:0)", fg="#D95D00", font=("Segoe UI", 11, "bold"))
        self.orange_hud.pack(side=tk.LEFT)
        self.status_hud = tk.Label(hud, text="Starting...", font=("Segoe UI", 11, "bold"))
        self.status_hud.pack(side=tk.LEFT, expand=True)
        self.pink_hud = tk.Label(hud, text="Pink: H=0 | Caps=0 (Res:0)", fg="#C2185B", font=("Segoe UI", 11, "bold"))
        self.pink_hud.pack(side=tk.RIGHT)

        # Canvas
        self.canvas = tk.Canvas(
            self.root,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg="#7EC8E3",
            highlightthickness=1,
            highlightbackground="#444444",
        )
        self.canvas.pack(padx=12, pady=6, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Configure>", lambda _e: self._draw())

        # Bottom action strip
        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill=tk.X)
        self.deploy_chk = ttk.Checkbutton(
            bottom,
            text="Deploy Reserved Cap with Next Brick",
            variable=self.deploy_cap_var,
        )
        self.deploy_chk.pack(side=tk.LEFT, padx=8)
        self.pass_btn = ttk.Button(bottom, text="PASS (Endgame)", command=self._on_pass, state=tk.DISABLED)
        self.pass_btn.pack(side=tk.LEFT, padx=6)
        self.stats_lbl = ttk.Label(bottom, text="Tip: Click a dashed slot to place a brick, or click your own cap to recall it to reserve.")
        self.stats_lbl.pack(side=tk.RIGHT, padx=8)

    def _make_agent(self, label: str, seed_offset: int = 0):
        choice = self.ai_var.get()
        depth = max(1, min(3, int(self.depth_var.get())))
        if choice == "Random":
            return RandomAgent(label, seed=int(time.time()) + seed_offset)
        if choice == "Greedy":
            return GreedyAgent(label, seed=int(time.time()) + seed_offset)
        if choice == "Alpha-Beta (ML-Ridge)":
            p = "models/ridge_eval.joblib"
            if os.path.exists(p):
                return AlphaBetaAgent(label, max_depth=depth, eval_fn=MLEvaluator(p))
        if choice == "Alpha-Beta (ML-Best)":
            p = "models/best_eval_model.joblib"
            if os.path.exists(p):
                return AlphaBetaAgent(label, max_depth=depth, eval_fn=MLEvaluator(p))
        return AlphaBetaAgent(label, max_depth=depth, eval_fn=heuristic_eval)

    def new_game(self) -> None:
        if self._auto_ai_job is not None:
            self.root.after_cancel(self._auto_ai_job)
            self._auto_ai_job = None
        self._game_id += 1
        self._busy = False
        self.deploy_cap_var.set(False)

        base = int(self.base_var.get())
        is_proposed = self.ruleset_var.get().startswith("Proposed")
        cfg = MetrasonConfig.proposed(base_size=base) if is_proposed else MetrasonConfig.original(base_size=base)
        self.game = MetrasonGame(cfg)
        self.env = MetrasonEnv(self.game)
        self.state = self.env.reset()

        mode = self.mode_var.get()
        self.ai_agents = {}
        if mode == "Human (Orange) vs AI (Pink)":
            self.human_players = {Player.ORANGE}
            self.ai_agents[Player.PINK] = self._make_agent("AI-Pink", 1)
        elif mode == "Human (Pink) vs AI (Orange)":
            self.human_players = {Player.PINK}
            self.ai_agents[Player.ORANGE] = self._make_agent("AI-Orange", 2)
        else:
            self.human_players = set()
            self.ai_agents[Player.ORANGE] = self._make_agent("AI-Orange", 1)
            self.ai_agents[Player.PINK] = GreedyAgent("Greedy-Pink", seed=42)

        self.stats_lbl.config(text="New game started! Click a dashed slot to place a brick or your own cap to recall.")
        self._draw()
        self._maybe_trigger_ai()

    def _on_pass(self) -> None:
        if self._busy or self.game is None or self.state is None or self.env is None:
            return
        if self.state.to_move not in self.human_players:
            return
        pass_act = Action.pass_turn()
        if pass_act in self.game.actions(self.state):
            self._apply_action(pass_act, 0.0, {})

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self._busy or self.game is None or self.state is None or self.env is None:
            return
        if self.game.is_terminal(self.state):
            return
        player = self.state.to_move
        if player not in self.human_players:
            return

        # 1. Check click on player's own on-board cap -> RECALL_CAP
        for x0, y0, x1, y1, r, c in self._cap_hitboxes:
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                recall = Action.recall_cap(r, c)
                if recall in self.game.actions(self.state):
                    self.deploy_cap_var.set(False)
                    self._apply_action(recall, 0.0, {})
                    return

        # 2. Check click on legal brick slot
        for x0, y0, x1, y1, r, c in self._slot_hitboxes:
            if x0 <= event.x <= x1 and y0 <= event.y <= y1:
                legal = self.game.actions(self.state)
                if self.deploy_cap_var.get():
                    act = Action.place_with_cap(r, c)
                    if act in legal:
                        self.deploy_cap_var.set(False)
                        self._apply_action(act, 0.0, {})
                        return
                act = Action.place_brick(r, c)
                if act in legal:
                    self.deploy_cap_var.set(False)
                    self._apply_action(act, 0.0, {})
                    return

    def _apply_action(
        self,
        action: Action,
        elapsed_ms: float,
        stats: dict,
        schedule_next_ai: bool = True,
    ) -> None:
        assert self.env is not None and self.game is not None
        actor = self.env.current_player()
        self.state, done, _ = self.env.step(action, decision_time_ms=elapsed_ms, agent_stats=stats)
        if "nodes_expanded" in stats:
            self.stats_lbl.config(
                text=(
                    f"Last: {actor.label} played {action} | {elapsed_ms:.1f} ms | "
                    f"val={stats.get('value', 0.0):+.3f} | "
                    f"nodes={stats['nodes_expanded']} | pruned={stats.get('nodes_pruned', 0)}"
                )
            )
        else:
            self.stats_lbl.config(text=f"Last: {actor.label} played {action} ({elapsed_ms:.1f} ms)")
        self._draw()
        if not done and schedule_next_ai:
            self._maybe_trigger_ai()

    def _scheduled_ai_turn(self, game_id: int) -> None:
        self._auto_ai_job = None
        if game_id != self._game_id:
            return
        self._maybe_trigger_ai()

    def _maybe_trigger_ai(self) -> None:
        if self.game is None or self.state is None or self.game.is_terminal(self.state):
            return
        player = self.state.to_move
        if player not in self.ai_agents:
            return
        self._busy = True
        agent = self.ai_agents[player]
        state_snap = self.state
        game_ref = self.game
        game_id = self._game_id

        def worker() -> None:
            t0 = time.perf_counter()
            act = agent.select_action(game_ref, state_snap)
            ms = (time.perf_counter() - t0) * 1000.0
            st = dict(getattr(agent, "last_stats", {}))
            self.root.after(0, lambda: self._finish_ai_move(game_id, act, ms, st))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_ai_move(self, game_id: int, action: Action, elapsed_ms: float, stats: dict) -> None:
        if game_id != self._game_id:
            return
        self._busy = False
        if self.game is None or self.state is None or self.game.is_terminal(self.state):
            return
        if not self.human_players:
            self._apply_action(action, elapsed_ms, stats, schedule_next_ai=False)
            if not self.game.is_terminal(self.state):
                self._auto_ai_job = self.root.after(
                    220,
                    lambda gid=game_id: self._scheduled_ai_turn(gid),
                )
        else:
            self._apply_action(action, elapsed_ms, stats, schedule_next_ai=True)

    def _draw(self) -> None:
        if self.game is None or self.state is None:
            return
        c = self.canvas
        c.delete("all")
        cw = max(400, c.winfo_width())
        ch = max(320, c.winfo_height())

        # Background sky & grass
        bg_img = self._get_sprite("bg", cw, ch)
        if bg_img is not None:
            c.create_image(0, 0, anchor=tk.NW, image=bg_img)
        else:
            c.create_rectangle(0, 0, cw, ch, fill="#87CEEB", outline="")

        ground_h = max(46, int(ch * 0.10))
        ground_y = ch - ground_h
        g_img = self._get_sprite("ground", cw, ground_h)
        if g_img is not None:
            c.create_image(0, ground_y, anchor=tk.NW, image=g_img)
        else:
            c.create_rectangle(0, ground_y, cw, ch, fill="#7CB342", outline="")

        st = self.state
        n = st.base_size
        # Compute brick geometry so pyramid fits cleanly with side margins for margin caps
        usable_w = cw * 0.78
        brick_w = min(68, usable_w / n)
        brick_h = max(18, min(30, (ground_y - 60) / (n + 0.8)))
        start_x = (cw - n * brick_w) / 2.0

        def slot_rect(row: int, col: int) -> tuple[float, float, float, float]:
            x0 = start_x + (col + row * 0.5) * brick_w
            y1 = ground_y - row * brick_h
            return x0, y1 - brick_h, x0 + brick_w, y1

        # Draw ground baseline
        c.create_line(start_x - 8, ground_y, start_x + n * brick_w + 8, ground_y, fill="#5D4037", width=3)

        # Draw legal brick slots for human convenience
        self._slot_hitboxes = []
        self._cap_hitboxes = []
        is_human_turn = (not self.game.is_terminal(st)) and (st.to_move in self.human_players)
        legal_slots = set(self.game.legal_brick_slots(st)) if is_human_turn else set()

        o_sprite = self._get_sprite("orange", max(8, int(brick_w - 1)), max(8, int(brick_h - 1)))
        p_sprite = self._get_sprite("pink", max(8, int(brick_w - 1)), max(8, int(brick_h - 1)))

        for r in range(n):
            for col in range(n - r):
                x0, y0, x1, y1 = slot_rect(r, col)
                val = st.grid[r][col]
                if val == int(Player.ORANGE):
                    if o_sprite is not None:
                        c.create_image((x0 + x1) / 2, (y0 + y1) / 2, image=o_sprite)
                    else:
                        c.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y1 - 1, fill="#F57C00", outline="#7A3400")
                elif val == int(Player.PINK):
                    if p_sprite is not None:
                        c.create_image((x0 + x1) / 2, (y0 + y1) / 2, image=p_sprite)
                    else:
                        c.create_rectangle(x0 + 1, y0 + 1, x1 - 1, y1 - 1, fill="#EC407A", outline="#880E4F")
                elif (r, col) in legal_slots:
                    outline_col = "#1565C0" if self.deploy_cap_var.get() else "#FFFFFF"
                    c.create_rectangle(
                        x0 + 2,
                        y0 + 2,
                        x1 - 2,
                        y1 - 2,
                        outline=outline_col,
                        dash=(4, 2),
                        width=2,
                        fill="#FFFFFF",
                        stipple="gray25",
                    )
                    self._slot_hitboxes.append((x0, y0, x1, y1, r, col))

        # Draw caps
        cap_w = max(22, int(brick_w * 0.96))
        cap_h = max(16, int(brick_h * 0.95))
        cap_sprite = self._get_sprite("cap", cap_w, cap_h)

        for cap in st.caps:
            if cap.status is CapStatus.IN_RESERVE:
                continue
            if cap.status is CapStatus.FREE_INSIDE:
                x0, y0, x1, y1 = slot_rect(cap.row or 0, cap.col or 0)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                border = "#555555"
            elif cap.status is CapStatus.FREE_MARGIN:
                y1 = ground_y - (cap.row or 0) * brick_h
                cy = y1 - brick_h / 2
                if cap.side <= 0:
                    cx = max(cap_w * 0.7, start_x - brick_w * 1.15)
                else:
                    cx = min(cw - cap_w * 0.7, start_x + n * brick_w + brick_w * 1.15)
                # Subtle dashed guide line across margin cap's row
                c.create_line(
                    cx,
                    cy,
                    start_x if cap.side <= 0 else start_x + n * brick_w,
                    cy,
                    fill="#37474F",
                    dash=(3, 4),
                    width=1,
                )
                border = "#37474F"
            else:  # ON_BOARD
                x0, y0, x1, y1 = slot_rect(cap.row or 0, cap.col or 0)
                cx = (x0 + x1) / 2
                cy = y0 - cap_h * 0.40
                border = "#E65100" if cap.owner is Player.ORANGE else "#AD1457"
                if is_human_turn and cap.owner is st.to_move:
                    self._cap_hitboxes.append((cx - cap_w / 2, cy - cap_h / 2, cx + cap_w / 2, cy + cap_h / 2, cap.row or 0, cap.col or 0))

            if cap_sprite is not None:
                c.create_image(cx, cy, image=cap_sprite)
            else:
                c.create_polygon(cx - cap_w / 2, cy + cap_h / 2, cx, cy - cap_h / 2, cx + cap_w / 2, cy + cap_h / 2, fill="#EFEBE9", outline=border, width=2)

            if cap.owner is not None:
                tag_color = "#FF6D00" if cap.owner is Player.ORANGE else "#E91E63"
                c.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, fill=tag_color, outline="white", width=1.5)
            else:
                tag = "FREE" if cap.status is CapStatus.FREE_INSIDE else "ROW"
                c.create_text(cx, cy + cap_h * 0.42, text=tag, fill="#263238", font=("Segoe UI", 7, "bold"))

        # Update HUD
        o_caps, p_caps = st.cap_counts()
        o_res = st.reserve_count(Player.ORANGE)
        p_res = st.reserve_count(Player.PINK)
        self.orange_hud.config(text=f"Orange: H={st.max_height(Player.ORANGE)} | Caps={o_caps} (Res:{o_res})")
        self.pink_hud.config(text=f"Pink: H={st.max_height(Player.PINK)} | Caps={p_caps} (Res:{p_res})")

        if self.game.is_terminal(st):
            w = self.game.winner(st)
            reason = self.game.termination_reason(st)
            if w is None:
                msg = f"DRAW! ({reason})"
            else:
                msg = f"{w.label.upper()} WINS! ({reason})"
            self.status_hud.config(text=msg, fg="#1B5E20")
            c.create_rectangle(cw / 2 - 190, 22, cw / 2 + 190, 68, fill="#FFFFFF", outline="#1B5E20", width=2)
            c.create_text(cw / 2, 45, text=msg, fill="#1B5E20", font=("Segoe UI", 16, "bold"))
            self.pass_btn.config(state=tk.DISABLED)
            self.deploy_chk.config(state=tk.DISABLED)
        else:
            turn_color = "#D95D00" if st.to_move is Player.ORANGE else "#C2185B"
            self.status_hud.config(text=f"Turn: {st.to_move.label} (Ply {st.ply})", fg=turn_color)
            can_pass = is_human_turn and (Action.pass_turn() in self.game.actions(st))
            self.pass_btn.config(state=tk.NORMAL if can_pass else tk.DISABLED)
            can_deploy = is_human_turn and (st.reserve_count(st.to_move) > 0)
            self.deploy_chk.config(state=tk.NORMAL if can_deploy else tk.DISABLED)


def run_gui() -> None:
    root = tk.Tk()
    MetrasonGUI(root)
    root.mainloop()
