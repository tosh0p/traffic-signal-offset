from __future__ import annotations

import contextlib
import io
import json
import random
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from simulator import GlobalConfig, Intersection, Simulator


@dataclass
class OptimizationResult:
    """
    最適化結果を格納するデータクラス。

    Attributes
    ----------
    best_offsets : list[float]
        最良オフセット（交差点順）。
    best_objective : float
        最良目的関数値 [秒/台]。
    best_start_id : int
        最良解が得られたスタート番号（1始まり）。
    n_evaluations : int
        実評価回数（キャッシュヒットを除く）。
    n_cache_hits : int
        キャッシュヒット回数。
    log : pd.DataFrame
        試行過程ログ。
    """

    best_offsets: list[float]
    best_objective: float
    best_start_id: int
    n_evaluations: int
    n_cache_hits: int
    log: pd.DataFrame


class OptimizationProblem:
    """
    オフセット → 目的関数値の変換を担う評価窓口。

    アルゴリズム側はこのクラスだけを知っていれば動ける設計。
    評価結果は tuple(offsets) をキーにキャッシュし、重複評価を防ぐ。

    Parameters
    ----------
    cfg : GlobalConfig
        シミュレーション設定。
    intersections : list[Intersection]
        交差点リスト（distance_m 昇順）。
    weight_up : Optional[float], optional
        上り重み。weight_down と共に None の場合は交通量比で自動計算。
    weight_down : Optional[float], optional
        下り重み。weight_up と共に None の場合は交通量比で自動計算。

    Attributes
    ----------
    weight_up : float
        正規化済み上り重み。
    weight_down : float
        正規化済み下り重み。
    """

    def __init__(
        self,
        cfg: GlobalConfig,
        intersections: list[Intersection],
        weight_up: Optional[float] = None,
        weight_down: Optional[float] = None,
    ) -> None:
        self.cfg: GlobalConfig = cfg
        self.intersections: list[Intersection] = intersections

        # 重みの決定
        if weight_up is None and weight_down is None:
            # 両方 None: 交通量比で自動計算
            w_up = cfg.flow_rate_vph
            w_down = cfg.flow_rate_downbound_vph
        else:
            # 両方指定（片方のみ指定は呼び出し元でバリデーション済みの想定）
            w_up = float(weight_up)
            w_down = float(weight_down)

        total = w_up + w_down
        self.weight_up: float = w_up / total
        self.weight_down: float = w_down / total

        # キャッシュ
        self._cache: dict[tuple[float, ...], float] = {}
        self._n_evaluations: int = 0
        self._n_cache_hits: int = 0

    def evaluate(self, offsets: list[float]) -> float:
        """
        オフセットのリストを受け取り、目的関数値（加重平均系統遅れ）を返す。

        Parameters
        ----------
        offsets : list[float]
            交差点順のオフセット [秒]。長さは intersections と同じ。
            offsets[0] は常に 0.0 であること（交差点1固定）。

        Returns
        -------
        float
            加重平均系統遅れ [秒/台]。
        """
        key = tuple(offsets)
        if key in self._cache:
            self._n_cache_hits += 1
            return self._cache[key]

        # キャッシュミス: 元の intersections を変更せず新しいリストを生成
        new_intersections = [
            Intersection(
                inx.intersection_id,
                inx.distance_m,
                inx.green_time_s,
                offsets[i],
            )
            for i, inx in enumerate(self.intersections)
        ]

        sim = Simulator(self.cfg, new_intersections)
        sim.run(silent=True)
        # compute_delays() はシグネチャ固定で常にコンソール出力するため、
        # 最適化ループ中の出力をゼロにする目的で標準出力を抑制する（§8）。
        with contextlib.redirect_stdout(io.StringIO()):
            df = sim.compute_delays()

        steady_up = df[(df["direction"] == "up") & (~df["is_warmup"])]
        steady_down = df[(df["direction"] == "down") & (~df["is_warmup"])]
        delay_up = steady_up["delay_s"].mean()
        delay_down = steady_down["delay_s"].mean()

        w_up = self.weight_up
        w_down = self.weight_down
        f = (w_up * delay_up + w_down * delay_down) / (w_up + w_down)

        self._cache[key] = f
        self._n_evaluations += 1
        return f


def _to_int_offsets(offsets: list[float]) -> list:
    """整数値のオフセットを int に変換して表示用リストを返す。"""
    return [int(o) if float(o).is_integer() else o for o in offsets]


class BaseOptimizer(ABC):
    """
    最適化アルゴリズムの共通インターフェース（抽象基底クラス）。

    Parameters
    ----------
    cfg : GlobalConfig
        サイクル長などシミュレーション設定。
    optimizer_cfg : dict
        base_config.yaml の optimizer セクション。
    """

    def __init__(self, cfg: GlobalConfig, optimizer_cfg: dict) -> None:
        self.cfg: GlobalConfig = cfg
        self.optimizer_cfg: dict = optimizer_cfg

    @abstractmethod
    def optimize(self, problem: OptimizationProblem) -> OptimizationResult:
        """最適化を実行し結果を返す。"""

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """出力ファイル名に使用するアルゴリズム識別子（例: "hillclimb"）。"""


class HillClimbOptimizer(BaseOptimizer):
    """
    マルチスタート・2段階ヒルクライム（粗→細）法によるオフセット最適化。

    各交差点のオフセットを [0, C) の離散値で探索する。
    交差点1のオフセットは常に 0.0 に固定し、探索次元を N-1 に削減する。

    Parameters
    ----------
    cfg : GlobalConfig
        サイクル長などシミュレーション設定。
    optimizer_cfg : dict
        base_config.yaml の optimizer セクション。
    """

    algorithm_name = "hillclimb"

    def __init__(self, cfg: GlobalConfig, optimizer_cfg: dict) -> None:
        super().__init__(cfg, optimizer_cfg)
        self.step_coarse_s: float = float(optimizer_cfg["step_coarse_s"])
        self.step_fine_s: float = float(optimizer_cfg["step_fine_s"])
        self.n_starts: int = int(optimizer_cfg["n_starts"])
        self.random_seed: Optional[int] = optimizer_cfg.get("random_seed")
        # optimize() で生成した最適化結果サマリ（ファイル出力用に保持）
        self.result_summary_text: str = ""

        # エラー処理（§6.9）
        if self.n_starts <= 0:
            raise ValueError(f"n_starts は正の整数である必要があります（指定値: {self.n_starts}）")
        if self.step_fine_s >= self.step_coarse_s:
            warnings.warn(
                f"step_fine_s ({self.step_fine_s}) >= step_coarse_s ({self.step_coarse_s}) です。"
                "2段階探索の意図に反する可能性があります。",
                UserWarning,
            )

    def _generate_initial_offsets(self, n_intersections: int) -> list[float]:
        """
        ランダムな初期オフセットを生成する。

        交差点1（index 0）は 0.0 固定、他は [0, C) の一様乱数。

        Parameters
        ----------
        n_intersections : int
            交差点数。

        Returns
        -------
        list[float]
            初期オフセットのリスト。
        """
        C = self.cfg.common_cycle_length_s
        offsets = [0.0]
        for _ in range(n_intersections - 1):
            offsets.append(float(random.randint(0, int(C) - 1)))
        return offsets

    def _get_neighbors(self, offsets: list[float], step: float) -> list[list[float]]:
        """
        座標降下法の近傍を列挙する。

        探索次元（index 1 以降）のオフセットを ±step 変化させた点を返す。
        各近傍は1つの交差点のみを変化させる。

        Parameters
        ----------
        offsets : list[float]
            現在のオフセット。
        step : float
            刻み幅 [秒]。

        Returns
        -------
        list[list[float]]
            近傍点のリスト（候補数 = (N-1) × 2）。
        """
        C = self.cfg.common_cycle_length_s
        neighbors = []
        for i in range(1, len(offsets)):  # index 0（交差点1）はスキップ
            for delta in [+step, -step]:
                neighbor = offsets[:]
                neighbor[i] = (offsets[i] + delta) % C
                neighbors.append(neighbor)
        return neighbors

    def _hill_climb(
        self,
        initial_offsets: list[float],
        step: float,
        phase: str,
        start_id: int,
        log_records: list[dict],
        problem: OptimizationProblem,
        gbest: dict,
    ) -> list[float]:
        """
        単一の初期点からヒルクライムを実行する。

        改善がなくなるまで近傍探索を繰り返す（座標降下法）。
        改善があったイテレーションのみログに記録する。

        Parameters
        ----------
        initial_offsets : list[float]
            探索開始点。
        step : float
            刻み幅 [秒]。
        phase : str
            "coarse" または "fine"。
        start_id : int
            スタート番号（1始まり）。
        log_records : list[dict]
            試行過程ログを追記するリスト。
        problem : OptimizationProblem
            評価窓口。
        gbest : dict
            全試行を通じた暫定最良（"obj"/"offsets"/"start_id"）を保持する可変辞書。

        Returns
        -------
        list[float]
            収束した局所最適オフセット。
        """
        phase_label = "粗探索" if phase == "coarse" else "精探索"
        step_disp = int(step) if float(step).is_integer() else step
        print(f"  [{phase_label}] step={step_disp}s")

        current = initial_offsets[:]
        iteration = 0

        while True:
            iteration += 1
            neighbors = self._get_neighbors(current, step)
            cached_before = set(problem._cache.keys())
            best_neighbor = min(neighbors, key=problem.evaluate)
            f_best = problem.evaluate(best_neighbor)
            f_current = problem.evaluate(current)

            if f_best < f_current:
                current = best_neighbor
                cache_hit = tuple(best_neighbor) in cached_before
                is_gbest = f_best < gbest["obj"]
                if is_gbest:
                    gbest["obj"] = f_best
                    gbest["offsets"] = current[:]
                    gbest["start_id"] = start_id
                log_records.append({
                    "start_id": start_id,
                    "phase": phase,
                    "iteration": iteration,
                    "offsets": json.dumps(_to_int_offsets(current)),
                    "objective": f_best,
                    "is_global_best": is_gbest,
                    "cache_hit": cache_hit,
                })
                mark = "  ★best" if is_gbest else ""
                print(f"    iter {iteration}: offsets={_to_int_offsets(current)}  "
                      f"f={f_best:5.2f}s{mark}")
            else:
                print(f"    収束:   offsets={_to_int_offsets(current)}  f={f_current:5.2f}s")
                break

        return current

    def optimize(self, problem: OptimizationProblem) -> OptimizationResult:
        """
        マルチスタート・2段階ヒルクライムを実行する。

        Parameters
        ----------
        problem : OptimizationProblem
            評価窓口。

        Returns
        -------
        OptimizationResult
            最適化結果。
        """
        if self.random_seed is not None:
            random.seed(self.random_seed)

        n_intersections = len(problem.intersections)

        # コンソール出力（§6.8）
        print("=" * 60)
        print("最適化開始")
        print(f"  アルゴリズム   : {self.algorithm_name}")
        print(f"  交差点数       : {n_intersections}")
        print(f"  探索次元       : {n_intersections - 1}  （交差点1固定）")
        print(f"  初期値数       : {self.n_starts}")
        print(f"  粗刻み幅       : {int(self.step_coarse_s)} s")
        print(f"  精刻み幅       : {int(self.step_fine_s)} s")
        print(f"  重み (上り/下り): {problem.weight_up:.3f} / {problem.weight_down:.3f}")
        print("=" * 60)

        gbest: dict = {"obj": float("inf"), "offsets": None, "start_id": -1}
        log_records: list[dict] = []

        for start_id in range(1, self.n_starts + 1):
            try:
                initial_offsets = self._generate_initial_offsets(n_intersections)
                print()
                print(f"[Start {start_id}/{self.n_starts}] "
                      f"初期オフセット: {_to_int_offsets(initial_offsets)}")

                # 第1段階: 粗探索
                local_best = self._hill_climb(
                    initial_offsets, self.step_coarse_s, "coarse",
                    start_id, log_records, problem, gbest,
                )
                # 第2段階: 精密探索（粗探索の収束点から開始）
                local_best = self._hill_climb(
                    local_best, self.step_fine_s, "fine",
                    start_id, log_records, problem, gbest,
                )

                local_obj = problem.evaluate(local_best)
                print(f"  → ローカル最適: f={local_obj:.2f}s")
            except Exception as e:
                # シミュレーション実行中の例外: スキップしてログに記録し次スタートへ
                print(f"  [警告] Start {start_id} で例外が発生したためスキップします: {e}")
                continue

        log_df = pd.DataFrame(log_records)

        result_lines = [
            "=" * 60,
            "【最適化結果】",
            f"  最良オフセット  : {_to_int_offsets(gbest['offsets'])}",
            f"  最良目的関数値  : {gbest['obj']:.2f} 秒/台",
            f"  最良スタート番号: {gbest['start_id']}",
            f"  実評価回数      : {problem._n_evaluations} 回",
            f"  キャッシュヒット: {problem._n_cache_hits} 回",
            "=" * 60,
        ]
        self.result_summary_text = "\n".join(result_lines)
        print()
        print(self.result_summary_text)

        return OptimizationResult(
            best_offsets=gbest["offsets"],
            best_objective=gbest["obj"],
            best_start_id=gbest["start_id"],
            n_evaluations=problem._n_evaluations,
            n_cache_hits=problem._n_cache_hits,
            log=log_df,
        )
