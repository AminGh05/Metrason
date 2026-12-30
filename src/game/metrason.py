"""Metrason game rules implemented on top of the abstract Game interface.

Supports both the exact original specification (PDF + lecture transcript)
and the proposed enhanced variant via ``MetrasonConfig`` flags.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Optional

from .base import Game


EMPTY = -1


class Player(IntEnum):
    """The two competing players in Metrason."""

    ORANGE = 0
    PINK = 1

    @property
    def opponent(self) -> "Player":
        return Player.PINK if self is Player.ORANGE else Player.ORANGE

    @property
    def label(self) -> str:
        return "Orange" if self is Player.ORANGE else "Pink"

    @property
    def symbol(self) -> str:
        return "O" if self is Player.ORANGE else "P"


class ActionType(Enum):
    """Legal turn action types."""

    PLACE_BRICK = "PLACE_BRICK"
    RECALL_CAP = "RECALL_CAP"
    PLACE_WITH_CAP = "PLACE_WITH_CAP"
    PASS = "PASS"


@dataclass(frozen=True)
class Action:
    """Immutable representation of a player move."""

    kind: ActionType
    row: Optional[int] = None
    col: Optional[int] = None

    @staticmethod
    def place_brick(row: int, col: int) -> "Action":
        return Action(ActionType.PLACE_BRICK, row, col)

    @staticmethod
    def recall_cap(row: int, col: int) -> "Action":
        return Action(ActionType.RECALL_CAP, row, col)

    @staticmethod
    def place_with_cap(row: int, col: int) -> "Action":
        return Action(ActionType.PLACE_WITH_CAP, row, col)

    @staticmethod
    def pass_turn() -> "Action":
        return Action(ActionType.PASS)

    def __str__(self) -> str:
        if self.kind is ActionType.PASS:
            return "PASS"
        tag = {
            ActionType.PLACE_BRICK: "BRICK",
            ActionType.RECALL_CAP: "RECALL",
            ActionType.PLACE_WITH_CAP: "BRICK+CAP",
        }[self.kind]
        return f"{tag}(r={self.row}, c={self.col})"


class CapStatus(Enum):
    """Lifecycle states of a paper cap."""

    FREE_INSIDE = "FREE_INSIDE"   # Floating on an exact (row, col) inside pyramid
    FREE_MARGIN = "FREE_MARGIN"   # Floating outside pyramid on a given row
    ON_BOARD = "ON_BOARD"         # Owned and resting on a brick at (row, col)
    IN_RESERVE = "IN_RESERVE"     # Owned and stored off-board for redeployment


@dataclass(frozen=True)
class Cap:
    """Immutable cap state."""

    cap_id: int
    status: CapStatus
    owner: Optional[Player] = None
    row: Optional[int] = None
    col: Optional[int] = None
    side: int = 0  # For FREE_MARGIN: -1 (left margin), +1 (right margin)


@dataclass(frozen=True)
class MetrasonConfig:
    """Configuration controlling original vs. proposed Metrason rules."""

    base_size: int = 15
    num_caps: int = 3
    cap_init_mode: str = "random"            # "random" or "symmetric"
    starting_player: Optional[Player] = None # None = random at game start
    tie_break_by_caps: bool = False          # Proposed enhancement
    allow_double_free_cap_win: bool = False  # Optional rule mentioned in session
    max_recalls_per_player: Optional[int] = None
    max_no_brick_plies: int = 8              # Anti-loop termination guard
    require_same_color_support: bool = False # Optional action-space restriction

    def __post_init__(self) -> None:
        if self.base_size < 3:
            raise ValueError("base_size must be at least 3")
        if self.num_caps < 1:
            raise ValueError("num_caps must be at least 1")
        if self.cap_init_mode not in ("random", "symmetric"):
            raise ValueError("cap_init_mode must be 'random' or 'symmetric'")
        if self.max_no_brick_plies < 1:
            raise ValueError("max_no_brick_plies must be at least 1")
        if self.max_recalls_per_player is not None and self.max_recalls_per_player < 0:
            raise ValueError("max_recalls_per_player must be non-negative or None")

    @classmethod
    def original(cls, **overrides) -> "MetrasonConfig":
        """Official original rules from Metrason.pdf (base=15, 3 random caps)."""
        defaults = dict(
            base_size=15,
            num_caps=3,
            cap_init_mode="random",
            starting_player=None,
            tie_break_by_caps=False,
            allow_double_free_cap_win=False,
            max_recalls_per_player=None,
            max_no_brick_plies=8,
            require_same_color_support=False,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def proposed(cls, **overrides) -> "MetrasonConfig":
        """Proposed enhanced ruleset (symmetric caps, tie-breaks, recall limit)."""
        defaults = dict(
            base_size=15,
            num_caps=3,
            cap_init_mode="symmetric",
            starting_player=None,
            tie_break_by_caps=True,
            allow_double_free_cap_win=False,
            max_recalls_per_player=3,
            max_no_brick_plies=6,
            require_same_color_support=False,
        )
        defaults.update(overrides)
        return cls(**defaults)


@dataclass(frozen=True)
class MetrasonState:
    """Immutable state snapshot of a Metrason game."""

    grid: tuple[tuple[int, ...], ...]
    caps: tuple[Cap, ...]
    to_move: Player
    ply: int = 0
    no_brick_plies: int = 0
    recalls_used: tuple[int, int] = (0, 0)
    passed: bool = False
    double_cap_winner: Optional[Player] = None
    last_action: Optional[Action] = None

    @property
    def base_size(self) -> int:
        return len(self.grid)

    def is_valid_slot(self, row: int, col: int) -> bool:
        return 0 <= row < len(self.grid) and 0 <= col < len(self.grid[row])

    def highest_occupied_row(self) -> int:
        """Return 0-indexed highest row with any brick, or -1 if empty."""
        for r in range(len(self.grid) - 1, -1, -1):
            for cell in self.grid[r]:
                if cell != EMPTY:
                    return r
        return -1

    def max_height(self, player: Player) -> int:
        """Return 1-indexed highest brick height for ``player`` (0 if none)."""
        val = int(player)
        for r in range(len(self.grid) - 1, -1, -1):
            if val in self.grid[r]:
                return r + 1
        return 0

    def brick_counts(self) -> tuple[int, int]:
        """Return (orange_bricks, pink_bricks)."""
        orange = 0
        pink = 0
        for row in self.grid:
            for cell in row:
                if cell == 0:
                    orange += 1
                elif cell == 1:
                    pink += 1
        return orange, pink

    def cap_counts(self) -> tuple[int, int]:
        """Return total owned caps (on-board + reserve) as (orange, pink)."""
        orange = 0
        pink = 0
        for cap in self.caps:
            if cap.owner is Player.ORANGE:
                orange += 1
            elif cap.owner is Player.PINK:
                pink += 1
        return orange, pink

    def reserve_count(self, player: Player) -> int:
        return sum(
            1
            for cap in self.caps
            if cap.status is CapStatus.IN_RESERVE and cap.owner is player
        )

    def on_board_caps(self, player: Optional[Player] = None) -> list[Cap]:
        return [
            cap
            for cap in self.caps
            if cap.status is CapStatus.ON_BOARD and (player is None or cap.owner is player)
        ]

    def on_board_cap_positions(self) -> set[tuple[int, int]]:
        return {
            (cap.row, cap.col)
            for cap in self.caps
            if cap.status is CapStatus.ON_BOARD and cap.row is not None and cap.col is not None
        }

    def cap_at(self, row: int, col: int) -> Optional[Cap]:
        for cap in self.caps:
            if cap.status is CapStatus.ON_BOARD and cap.row == row and cap.col == col:
                return cap
        return None

    def free_inside_cap_at(self, row: int, col: int) -> Optional[Cap]:
        for cap in self.caps:
            if cap.status is CapStatus.FREE_INSIDE and cap.row == row and cap.col == col:
                return cap
        return None

    def free_margin_caps_at_row(self, row: int) -> list[Cap]:
        return [
            cap for cap in self.caps if cap.status is CapStatus.FREE_MARGIN and cap.row == row
        ]


def empty_grid(base_size: int) -> tuple[tuple[int, ...], ...]:
    """Create an empty triangular grid with row lengths N, N-1, ..., 1."""
    return tuple(tuple(EMPTY for _ in range(base_size - r)) for r in range(base_size))


class MetrasonGame(Game[MetrasonState, Action, Player]):
    """Concrete Metrason implementation conforming to the abstract Game interface."""

    def __init__(self, config: Optional[MetrasonConfig] = None) -> None:
        self.config = config or MetrasonConfig.original()

    # ------------------------------------------------------------------
    # State Initialization
    # ------------------------------------------------------------------

    def initial_state(self, seed: Optional[int] = None) -> MetrasonState:
        rng = random.Random(seed)
        start = self.config.starting_player
        if start is None:
            start = rng.choice([Player.ORANGE, Player.PINK])

        if self.config.cap_init_mode == "symmetric":
            caps = self._init_caps_symmetric(rng)
        else:
            caps = self._init_caps_random(rng)

        return MetrasonState(
            grid=empty_grid(self.config.base_size),
            caps=caps,
            to_move=start,
        )

    def _init_caps_random(self, rng: random.Random) -> tuple[Cap, ...]:
        n = self.config.base_size
        k = self.config.num_caps
        caps: list[Cap] = []
        used_inside: set[tuple[int, int]] = set()
        used_margin: set[tuple[int, int]] = set()

        for cid in range(k):
            # ~70% inside the potential pyramid, ~30% in the margin (matches PDF spirit)
            place_inside = rng.random() < 0.70 or n < 3
            if place_inside:
                for _ in range(100):
                    r = rng.randint(0, n - 1)
                    c = rng.randint(0, n - r - 1)
                    if (r, c) not in used_inside:
                        used_inside.add((r, c))
                        caps.append(Cap(cid, CapStatus.FREE_INSIDE, row=r, col=c))
                        break
                else:
                    place_inside = False

            if not place_inside:
                # Top row has no side room conceptually, prefer rows 0..n-2
                max_row = max(0, n - 2)
                for _ in range(100):
                    r = rng.randint(0, max_row)
                    side = rng.choice([-1, 1])
                    if (r, side) not in used_margin:
                        used_margin.add((r, side))
                        caps.append(Cap(cid, CapStatus.FREE_MARGIN, row=r, side=side))
                        break
                else:
                    # Guaranteed fallback: find any unused inside slot
                    for r in range(n):
                        for c in range(n - r):
                            if (r, c) not in used_inside:
                                used_inside.add((r, c))
                                caps.append(Cap(cid, CapStatus.FREE_INSIDE, row=r, col=c))
                                break
                        if len(caps) == cid + 1:
                            break
        return tuple(caps)

    def _init_caps_symmetric(self, rng: random.Random) -> tuple[Cap, ...]:
        """Generate a challenging, horizontally symmetric initial cap layout."""
        n = self.config.base_size
        k = self.config.num_caps
        caps: list[Cap] = []
        used_inside: set[tuple[int, int]] = set()
        cid = 0

        min_row = 1 if n >= 4 else 0
        # 1. Center-axis anchor(s) if k is odd
        if k % 2 == 1:
            lo = max(min_row, n // 3)
            hi = max(lo, (2 * n) // 3)
            hi = min(hi, n - 1)
            r_mid = rng.randint(lo, hi)
            c_mid = (n - r_mid - 1) // 2
            caps.append(Cap(cid, CapStatus.FREE_INSIDE, row=r_mid, col=c_mid))
            used_inside.add((r_mid, c_mid))
            cid += 1

        # 2. Symmetric left/right pairs for all remaining caps
        pair_max_row = max(min_row, n - 3)
        used_pair_rows: set[int] = set()
        while cid + 1 < k:
            use_margin = rng.random() < 0.35 and n >= 4
            r = rng.randint(min_row, pair_max_row)
            # Try to avoid duplicating exact row where possible
            for _ in range(20):
                if r not in used_pair_rows:
                    break
                r = rng.randint(min_row, pair_max_row)
            used_pair_rows.add(r)

            if use_margin:
                caps.append(Cap(cid, CapStatus.FREE_MARGIN, row=r, side=-1))
                caps.append(Cap(cid + 1, CapStatus.FREE_MARGIN, row=r, side=1))
                cid += 2
            else:
                width = n - r
                max_left = max(0, (width // 2) - 1)
                c_left = rng.randint(0, max_left)
                c_right = width - 1 - c_left
                if c_left == c_right or (r, c_left) in used_inside or (r, c_right) in used_inside:
                    # Fallback to symmetric margin pair on that row
                    caps.append(Cap(cid, CapStatus.FREE_MARGIN, row=r, side=-1))
                    caps.append(Cap(cid + 1, CapStatus.FREE_MARGIN, row=r, side=1))
                else:
                    used_inside.add((r, c_left))
                    used_inside.add((r, c_right))
                    caps.append(Cap(cid, CapStatus.FREE_INSIDE, row=r, col=c_left))
                    caps.append(Cap(cid + 1, CapStatus.FREE_INSIDE, row=r, col=c_right))
                cid += 2

        return tuple(caps)

    # ------------------------------------------------------------------
    # Abstract Game Interface
    # ------------------------------------------------------------------

    def to_move(self, state: MetrasonState) -> Player:
        return state.to_move

    def legal_brick_slots(self, state: MetrasonState) -> list[tuple[int, int]]:
        """Return all legal (row, col) coordinates where a new brick may be placed."""
        grid = state.grid
        n = len(grid)
        capped = state.on_board_cap_positions()
        player = int(state.to_move)
        same_color = self.config.require_same_color_support
        slots: list[tuple[int, int]] = []

        for r in range(n):
            row = grid[r]
            row_len = len(row)
            for c in range(row_len):
                if row[c] != EMPTY:
                    continue
                # Adjacent horizontal cap blocking rule (Section 7 of PDF)
                if (r, c - 1) in capped or (r, c + 1) in capped:
                    continue
                # Masonry support rule (Section 4 of PDF)
                if r > 0:
                    left_sup = grid[r - 1][c]
                    right_sup = grid[r - 1][c + 1]
                    if left_sup == EMPTY or right_sup == EMPTY:
                        continue
                    if (r - 1, c) in capped or (r - 1, c + 1) in capped:
                        continue
                    if same_color and left_sup != player and right_sup != player:
                        continue
                slots.append((r, c))
        return slots

    def _can_recall(self, state: MetrasonState, player: Player) -> bool:
        limit = self.config.max_recalls_per_player
        if limit is not None and state.recalls_used[int(player)] >= limit:
            return False
        return True

    def actions(self, state: MetrasonState) -> list[Action]:
        if self.is_terminal(state):
            return []

        player = state.to_move
        brick_slots = self.legal_brick_slots(state)
        has_reserve = state.reserve_count(player) > 0
        free_inside = {
            (cap.row, cap.col)
            for cap in state.caps
            if cap.status is CapStatus.FREE_INSIDE and cap.row is not None and cap.col is not None
        }
        free_margin_rows = {
            cap.row for cap in state.caps if cap.status is CapStatus.FREE_MARGIN and cap.row is not None
        }

        legal: list[Action] = []
        for r, c in brick_slots:
            legal.append(Action.place_brick(r, c))
            # Cannot deploy reserved cap onto a slot that captures a free cap (max 1 cap per brick)
            if has_reserve and (r, c) not in free_inside and r not in free_margin_rows:
                legal.append(Action.place_with_cap(r, c))

        recalls: list[Action] = []
        if self._can_recall(state, player):
            for cap in state.on_board_caps(player):
                recalls.append(Action.recall_cap(cap.row, cap.col))  # type: ignore[arg-type]

        legal.extend(recalls)

        # Endgame rule: if no brick placement is possible, player may PASS instead of recalling
        if not brick_slots and recalls:
            legal.append(Action.pass_turn())

        return legal

    def result(self, state: MetrasonState, action: Action) -> MetrasonState:
        if self.is_terminal(state):
            raise ValueError("Cannot apply action to a terminal state.")

        player = state.to_move
        next_player = player.opponent
        grid_list = [list(row) for row in state.grid]
        caps_list = list(state.caps)
        recalls_used = list(state.recalls_used)
        no_brick_plies = state.no_brick_plies
        passed = False
        double_cap_winner = state.double_cap_winner

        if action.kind is ActionType.PLACE_BRICK:
            r, c = action.row, action.col
            if r is None or c is None or (r, c) not in self.legal_brick_slots(state):
                raise ValueError(f"Illegal brick placement: {action}")

            grid_list[r][c] = int(player)
            no_brick_plies = 0

            # Capture free caps per PDF Section 5
            inside_idx = next(
                (
                    i
                    for i, cap in enumerate(caps_list)
                    if cap.status is CapStatus.FREE_INSIDE and cap.row == r and cap.col == c
                ),
                None,
            )
            margin_idx = next(
                (
                    i
                    for i, cap in enumerate(caps_list)
                    if cap.status is CapStatus.FREE_MARGIN and cap.row == r
                ),
                None,
            )

            if inside_idx is not None and margin_idx is not None and self.config.allow_double_free_cap_win:
                caps_list[inside_idx] = Cap(
                    caps_list[inside_idx].cap_id,
                    CapStatus.ON_BOARD,
                    owner=player,
                    row=r,
                    col=c,
                )
                caps_list[margin_idx] = Cap(
                    caps_list[margin_idx].cap_id,
                    CapStatus.IN_RESERVE,
                    owner=player,
                )
                double_cap_winner = player
            elif inside_idx is not None:
                # Inside-pyramid exact match takes strict priority over margin cap
                caps_list[inside_idx] = Cap(
                    caps_list[inside_idx].cap_id,
                    CapStatus.ON_BOARD,
                    owner=player,
                    row=r,
                    col=c,
                )
            elif margin_idx is not None:
                caps_list[margin_idx] = Cap(
                    caps_list[margin_idx].cap_id,
                    CapStatus.ON_BOARD,
                    owner=player,
                    row=r,
                    col=c,
                )

        elif action.kind is ActionType.PLACE_WITH_CAP:
            r, c = action.row, action.col
            if r is None or c is None or (r, c) not in self.legal_brick_slots(state):
                raise ValueError(f"Illegal PLACE_WITH_CAP placement: {action}")
            if state.free_inside_cap_at(r, c) is not None or state.free_margin_caps_at_row(r):
                raise ValueError("Cannot deploy reserved cap onto a slot capturing a free cap.")

            reserve_idx = next(
                (
                    i
                    for i, cap in enumerate(caps_list)
                    if cap.status is CapStatus.IN_RESERVE and cap.owner is player
                ),
                None,
            )
            if reserve_idx is None:
                raise ValueError(f"Player {player.label} has no reserved cap to deploy.")

            grid_list[r][c] = int(player)
            no_brick_plies = 0
            caps_list[reserve_idx] = Cap(
                caps_list[reserve_idx].cap_id,
                CapStatus.ON_BOARD,
                owner=player,
                row=r,
                col=c,
            )

        elif action.kind is ActionType.RECALL_CAP:
            r, c = action.row, action.col
            if not self._can_recall(state, player):
                raise ValueError(f"Player {player.label} has reached the recall limit.")
            cap_idx = next(
                (
                    i
                    for i, cap in enumerate(caps_list)
                    if cap.status is CapStatus.ON_BOARD
                    and cap.owner is player
                    and cap.row == r
                    and cap.col == c
                ),
                None,
            )
            if cap_idx is None:
                raise ValueError(f"Illegal RECALL_CAP action: {action}")
            caps_list[cap_idx] = Cap(
                caps_list[cap_idx].cap_id,
                CapStatus.IN_RESERVE,
                owner=player,
            )
            no_brick_plies += 1
            recalls_used[int(player)] += 1

        elif action.kind is ActionType.PASS:
            if self.legal_brick_slots(state):
                raise ValueError("PASS is only legal when no brick placement is available.")
            passed = True
            no_brick_plies += 1

        else:
            raise ValueError(f"Unknown action kind: {action.kind}")

        return MetrasonState(
            grid=tuple(tuple(row) for row in grid_list),
            caps=tuple(caps_list),
            to_move=next_player,
            ply=state.ply + 1,
            no_brick_plies=no_brick_plies,
            recalls_used=(recalls_used[0], recalls_used[1]),
            passed=passed,
            double_cap_winner=double_cap_winner,
            last_action=action,
        )

    def termination_reason(self, state: MetrasonState) -> Optional[str]:
        """Return a short reason string if ``state`` is terminal, else None."""
        if state.double_cap_winner is not None:
            return "double_free_cap"
        o_caps, p_caps = state.cap_counts()
        if o_caps >= self.config.num_caps or p_caps >= self.config.num_caps:
            return "all_caps_captured"
        if state.passed:
            return "pass"
        if state.no_brick_plies >= self.config.max_no_brick_plies:
            return "max_no_brick_plies"
        if not self.legal_brick_slots(state):
            if not (self._can_recall(state, state.to_move) and state.on_board_caps(state.to_move)):
                return "no_legal_moves"
        return None

    def is_terminal(self, state: MetrasonState) -> bool:
        return self.termination_reason(state) is not None

    def winner(self, state: MetrasonState) -> Optional[Player]:
        """Determine the winner of ``state`` (None means draw)."""
        if state.double_cap_winner is not None:
            return state.double_cap_winner

        o_caps, p_caps = state.cap_counts()
        if o_caps >= self.config.num_caps:
            return Player.ORANGE
        if p_caps >= self.config.num_caps:
            return Player.PINK

        top_row = state.highest_occupied_row()
        if top_row < 0:
            return None

        row = state.grid[top_row]
        has_o = int(Player.ORANGE) in row
        has_p = int(Player.PINK) in row
        if has_o and not has_p:
            return Player.ORANGE
        if has_p and not has_o:
            return Player.PINK

        # Both colors present in highest occupied row
        if self.config.tie_break_by_caps:
            if o_caps > p_caps:
                return Player.ORANGE
            if p_caps > o_caps:
                return Player.PINK
            o_top = row.count(int(Player.ORANGE))
            p_top = row.count(int(Player.PINK))
            if o_top > p_top:
                return Player.ORANGE
            if p_top > o_top:
                return Player.PINK

        return None

    def utility(self, state: MetrasonState, player: Player) -> float:
        w = self.winner(state)
        if w is None:
            return 0.0
        return 1.0 if w is player else -1.0

    # ------------------------------------------------------------------
    # Rendering (Text / CLI)
    # ------------------------------------------------------------------

    def render(self, state: MetrasonState) -> str:
        n = state.base_size
        capped = {
            (cap.row, cap.col): cap
            for cap in state.caps
            if cap.status is CapStatus.ON_BOARD
        }
        free_inside = {
            (cap.row, cap.col)
            for cap in state.caps
            if cap.status is CapStatus.FREE_INSIDE
        }
        left_margins = {
            cap.row for cap in state.caps if cap.status is CapStatus.FREE_MARGIN and cap.side <= 0
        }
        right_margins = {
            cap.row for cap in state.caps if cap.status is CapStatus.FREE_MARGIN and cap.side > 0
        }

        lines: list[str] = []
        o_caps, p_caps = state.cap_counts()
        o_res = state.reserve_count(Player.ORANGE)
        p_res = state.reserve_count(Player.PINK)
        lines.append(
            f"Ply {state.ply} | Turn: {state.to_move.label} | "
            f"Height O={state.max_height(Player.ORANGE)} P={state.max_height(Player.PINK)} | "
            f"Caps O={o_caps}(res:{o_res}) P={p_caps}(res:{p_res})"
        )
        lines.append("Legend: [O/P]=brick  [o/p]=capped brick  [^]=free cap  <=margin cap  .=empty")

        for r in range(n - 1, -1, -1):
            indent = "  " * r
            l_mark = "<^ " if r in left_margins else "   "
            r_mark = " ^>" if r in right_margins else "   "
            cells: list[str] = []
            for c in range(n - r):
                val = state.grid[r][c]
                if (r, c) in capped:
                    owner = capped[(r, c)].owner
                    cells.append(" o " if owner is Player.ORANGE else " p ")
                elif val == int(Player.ORANGE):
                    cells.append("[O]")
                elif val == int(Player.PINK):
                    cells.append("[P]")
                elif (r, c) in free_inside:
                    cells.append(" ^ ")
                else:
                    cells.append(" . ")
            lines.append(f"r{r:02d} {l_mark}{indent}{' '.join(cells)}{indent}{r_mark}")

        return "\n".join(lines)
