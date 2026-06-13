from __future__ import annotations

from typing import Optional

import pandas as pd

# 位置比較の許容誤差 [m]。浮動小数点誤差を吸収し到達・前方判定を安定させる。
POSITION_EPS = 1e-6


class GlobalConfig:
    """
    シミュレーション全体設定を保持するクラス。

    base_config.yaml の global セクションを dict として受け取り、
    各属性を float にキャストして格納する。

    Parameters
    ----------
    config_dict : dict
        base_config.yaml の global セクション。

    Attributes
    ----------
    common_cycle_length_s : float
        サイクル長 [秒]。
    simulation_time_s : float
        シミュレーション時間 [秒]。
    time_step_s : float
        タイムステップ [秒]。
    flow_rate_vph : float
        上り交通量 [台/時]。
    flow_rate_downbound_vph : float
        下り交通量 [台/時]。キーが存在しない場合は flow_rate_vph の値にフォールバック。
    v_free_kmh : float
        自由流速度 [km/h]。
    jam_distance_m : float
        車頭間距離（渋滞時）δ [m]。
    reaction_time_s : float
        反応時間 τ [秒]。
    """

    def __init__(self, config_dict: dict) -> None:
        self.common_cycle_length_s: float = float(config_dict["common_cycle_length_s"])
        self.simulation_time_s: float = float(config_dict["simulation_time_s"])
        self.time_step_s: float = float(config_dict["time_step_s"])
        self.flow_rate_vph: float = float(config_dict["flow_rate_vph"])
        self.flow_rate_downbound_vph: float = float(
            config_dict.get("flow_rate_downbound_vph", config_dict["flow_rate_vph"])
        )
        self.v_free_kmh: float = float(config_dict["v_free_kmh"])
        self.jam_distance_m: float = float(config_dict["jam_distance_m"])
        self.reaction_time_s: float = float(config_dict["reaction_time_s"])

    @property
    def v_free_ms(self) -> float:
        """自由流速度 [m/s]。"""
        return self.v_free_kmh / 3.6

    @property
    def headway_up_s(self) -> float:
        """上り流入時間間隔 [秒/台]。"""
        return 3600.0 / self.flow_rate_vph

    @property
    def headway_down_s(self) -> float:
        """下り流入時間間隔 [秒/台]。"""
        return 3600.0 / self.flow_rate_downbound_vph

    @property
    def saturation_flow_rate_vph(self) -> float:
        """飽和交通流率 S [台/時]。"""
        return 3600.0 / self.reaction_time_s


class Intersection:
    """
    単一交差点を表すクラス。上り・下り共通の同時青モデルを使用する。

    Parameters
    ----------
    intersection_id : int
        交差点ID。
    distance_m : float
        路線起点からの距離 [m]。
    green_time_s : float
        青時間 [秒]。
    offset_s : float
        オフセット [秒]。
    """

    def __init__(
        self,
        intersection_id: int,
        distance_m: float,
        green_time_s: float,
        offset_s: float,
    ) -> None:
        self.intersection_id: int = intersection_id
        self.distance_m: float = distance_m
        self.green_time_s: float = green_time_s
        self.offset_s: float = offset_s

    def is_green(self, current_time: float, cycle_length: float) -> bool:
        """
        指定時刻に青信号かどうかを返す。

        Parameters
        ----------
        current_time : float
            現在時刻 [秒]。
        cycle_length : float
            サイクル長 [秒]。

        Returns
        -------
        bool
            青信号なら True、赤信号なら False。
        """
        phase = (current_time - self.offset_s) % cycle_length
        return phase < self.green_time_s


class Vehicle:
    """
    1台の車両を表すクラス。

    「自由走行」と「完全停止（キュー待ち）」の2状態のみを持つ。
    上り（direction=+1）・下り（direction=-1）のロジックを符号演算で統一する。

    Parameters
    ----------
    vehicle_id : int
        車両ID。
    spawn_time : float
        発生時刻 [秒]。
    cfg : GlobalConfig
        シミュレーション設定。
    direction : int, optional
        進行方向。+1=上り / -1=下り。デフォルトは +1。
    initial_position : float, optional
        初期位置 [m]。デフォルトは 0.0。

    Attributes
    ----------
    vehicle_id : int
        車両ID。
    spawn_time : float
        発生時刻 [秒]。
    direction : int
        進行方向（+1=上り / -1=下り）。
    position : float
        現在位置 [m]。
    speed : float
        現在速度 [m/s]。初期値は cfg.v_free_ms。
    cfg : GlobalConfig
        設定参照。
    trajectory : list[tuple[float, float]]
        (時刻, 位置) の軌跡リスト。
    arrival_time : Optional[float]
        完走時刻（未完走時は None）。
    _in_queue : bool
        キュー状態フラグ。
    _queue_start_time : float
        発進時刻の記録。キュー未経験車が誤って反応時間制約を発動しないよう -inf で初期化する。
    _last_lead_departure_time : float
        先行車消滅時のフォールバック用。先行車消滅後も反応時間制約を継続するための記憶値。-inf で初期化する。
    """

    def __init__(
        self,
        vehicle_id: int,
        spawn_time: float,
        cfg: GlobalConfig,
        direction: int = +1,
        initial_position: float = 0.0,
    ) -> None:
        self.vehicle_id: int = vehicle_id
        self.spawn_time: float = spawn_time
        self.direction: int = direction
        self.position: float = initial_position
        self.speed: float = cfg.v_free_ms
        self.cfg: GlobalConfig = cfg
        self.trajectory: list[tuple[float, float]] = [(spawn_time, initial_position)]
        self.arrival_time: Optional[float] = None
        self._in_queue: bool = False
        self._queue_start_time: float = -float("inf")
        self._last_lead_departure_time: float = -float("inf")

    @property
    def is_finished(self) -> bool:
        """完走済みかどうかを返す。"""
        return self.arrival_time is not None

    def update(
        self,
        dt: float,
        current_time: float,
        lead_vehicle: Optional[Vehicle],
        next_signal: Optional[Intersection],
        cycle_length: float,
    ) -> None:
        """
        1タイムステップ分だけ車両状態を更新する。

        STEP 1: 前方制約位置の算出 → STEP 2: キュー遷移判定
        → STEP 3: キュー発進可否（反応時間制約） → STEP 4: 自由走行・クランプ
        の4段階で処理する。

        Parameters
        ----------
        dt : float
            タイムステップ [秒]。
        current_time : float
            現在時刻 [秒]。
        lead_vehicle : Optional[Vehicle]
            同方向の直前を走る先行車。存在しなければ None。
        next_signal : Optional[Intersection]
            進行方向直前の交差点。存在しなければ None。
        cycle_length : float
            サイクル長 [秒]。
        """
        d = self.direction

        # --- STEP 1: 前方制約位置の算出 ---
        # 制約A（赤信号停止線）
        red_stop_line: Optional[float] = None
        if next_signal is not None and not next_signal.is_green(current_time, cycle_length):
            red_stop_line = next_signal.distance_m

        # 制約B（先行車バリア）
        lead_barrier: Optional[float] = None
        if lead_vehicle is not None:
            lead_barrier = lead_vehicle.position - self.cfg.jam_distance_m * d

        # --- STEP 2: キュー状態への遷移判定 ---
        at_red_signal = (
            red_stop_line is not None
            and (self.position - red_stop_line) * d >= -POSITION_EPS
        )

        at_stopped_lead = (
            lead_vehicle is not None
            and lead_vehicle.speed == 0.0
            and lead_barrier is not None
            and (self.position - lead_barrier) * d >= -POSITION_EPS
        )

        is_blocked = at_red_signal or at_stopped_lead

        if is_blocked:
            self.speed = 0.0
            # at_red_signal と at_stopped_lead が同時に真の場合は at_red_signal を優先
            if at_red_signal and red_stop_line is not None:
                self.position = red_stop_line
            elif at_stopped_lead and lead_barrier is not None:
                self.position = lead_barrier
            self._in_queue = True
            self.trajectory.append((current_time + dt, self.position))
            return

        # --- STEP 3: キュー発進の可否（反応時間制約） ---
        if self._in_queue:
            can_depart = True

            if lead_vehicle is not None:
                # 先行車の発進時刻を記憶（先行車消滅後のフォールバック用）
                self._last_lead_departure_time = lead_vehicle._queue_start_time
                elapsed = current_time - lead_vehicle._queue_start_time
                if elapsed < self.cfg.reaction_time_s:
                    can_depart = False
            else:
                # 先行車が消滅済み: 最後に記憶した発進時刻で代替判定
                elapsed = current_time - self._last_lead_departure_time
                if elapsed < self.cfg.reaction_time_s:
                    can_depart = False

            if not can_depart:
                self.speed = 0.0
                self.trajectory.append((current_time + dt, self.position))
                return

            # 発進
            self._queue_start_time = current_time
            self._last_lead_departure_time = -float("inf")
            self._in_queue = False

        # --- STEP 4: 自由走行・クランプ処理 ---
        self.speed = self.cfg.v_free_ms
        next_pos = self.position + self.speed * dt * d

        # 前方にある有効な制約のみを収集する
        clamp_barriers: list[float] = []
        for b in [red_stop_line, lead_barrier]:
            if b is not None and (b - self.position) * d > -POSITION_EPS:
                clamp_barriers.append(b)

        if clamp_barriers:
            # 最近傍の制約を選択（上り: min、下り: max）
            clamp_pos = min(clamp_barriers) if d == +1 else max(clamp_barriers)

            if (next_pos - clamp_pos) * d >= 0:
                next_pos = clamp_pos
                # クランプ発生時、キュー遷移を判定
                # （赤信号 or 停止中先行車のみ。走行中先行車への追従クランプでは遷移しない）
                if (
                    red_stop_line is not None
                    and (next_pos - red_stop_line) * d >= -POSITION_EPS
                ):
                    self.speed = 0.0
                    self._in_queue = True
                elif (
                    lead_vehicle is not None
                    and lead_vehicle.speed == 0.0
                    and lead_barrier is not None
                    and (next_pos - lead_barrier) * d >= -POSITION_EPS
                ):
                    self.speed = 0.0
                    self._in_queue = True

        self.position = next_pos
        self.trajectory.append((current_time + dt, self.position))


class Simulator:
    """
    交通流ミクロシミュレーションの計算エンジン。

    GlobalConfig と Intersection リストをメモリ上で受け取り、
    上り・下り双方向の車両軌跡を計算する。ファイルI/O・グラフ描画は持たない。

    Parameters
    ----------
    cfg : GlobalConfig
        シミュレーション設定。
    intersections : list[Intersection]
        交差点リスト（distance_m 昇順にソート済みであること）。

    Attributes
    ----------
    end_distance_up_m : float
        上りの終点位置 [m]。
    end_distance_down_m : float
        下りの終点位置 [m]。
    spawn_position_down_m : float
        下り車両の発生位置 [m]。
    ideal_travel_time_s : float
        理想旅行時間 [秒]（上り・下り共通）。
    finished_vehicles : list[Vehicle]
        完走した車両のリスト。
    """

    def __init__(self, cfg: GlobalConfig, intersections: list[Intersection]) -> None:
        self.cfg: GlobalConfig = cfg
        self.intersections: list[Intersection] = intersections

        # 座標計算
        _last_inx_dist = max(inx.distance_m for inx in self.intersections)
        _first_inx_dist = min(inx.distance_m for inx in self.intersections)
        _half_step = cfg.v_free_ms * cfg.time_step_s * 0.5

        self.end_distance_up_m: float = _last_inx_dist + _half_step
        self.end_distance_down_m: float = _first_inx_dist - _half_step
        self.spawn_position_down_m: float = _last_inx_dist + _first_inx_dist
        self.ideal_travel_time_s: float = self.end_distance_up_m / cfg.v_free_ms

        # 変数初期化
        self.vehicles: list[Vehicle] = []
        self.finished_vehicles: list[Vehicle] = []
        self._next_spawn_time_up: float = 0.0
        self._next_spawn_time_down: float = 0.0
        self._next_vehicle_id: int = 0
        self._warmup_end_time_up: Optional[float] = None
        self._warmup_end_time_down: Optional[float] = None
        # compute_delays() で生成した系統遅れ解析結果サマリ（ファイル出力用に保持）
        self.delay_summary_text: str = ""

    def _get_next_signal(self, vehicle: Vehicle) -> Optional[Intersection]:
        """
        車両の進行方向直前にある交差点を返す。

        Parameters
        ----------
        vehicle : Vehicle
            対象車両。

        Returns
        -------
        Optional[Intersection]
            前方直近の交差点。存在しなければ None。
        """
        if vehicle.direction == +1:
            candidates = [
                inx for inx in self.intersections
                if inx.distance_m > vehicle.position - POSITION_EPS
            ]
            if not candidates:
                return None
            return min(candidates, key=lambda inx: inx.distance_m)
        else:
            candidates = [
                inx for inx in self.intersections
                if inx.distance_m < vehicle.position + POSITION_EPS
            ]
            if not candidates:
                return None
            return max(candidates, key=lambda inx: inx.distance_m)

    def _get_lead_vehicle(self, vehicle: Vehicle) -> Optional[Vehicle]:
        """
        同方向で直前を走る先行車を返す。

        Parameters
        ----------
        vehicle : Vehicle
            対象車両。

        Returns
        -------
        Optional[Vehicle]
            前方最近傍の同方向車両。存在しなければ None。
        """
        candidates = [
            v for v in self.vehicles
            if v.vehicle_id != vehicle.vehicle_id
            and v.direction == vehicle.direction
            and (v.position - vehicle.position) * vehicle.direction > 0
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda v: (v.position - vehicle.position) * vehicle.direction,
        )

    def run(self, silent: bool = False) -> None:
        """
        シミュレーションを実行する。

        Parameters
        ----------
        silent : bool, optional
            True のとき全コンソール出力（print）を抑制する。
            最適化ループ中は True で呼び出す。デフォルトは False。
        """
        dt = self.cfg.time_step_s
        C = self.cfg.common_cycle_length_s
        t = 0.0

        while t < self.cfg.simulation_time_s:
            # 上り車両生成
            if t >= self._next_spawn_time_up:
                v = Vehicle(vehicle_id=self._next_vehicle_id, spawn_time=t,
                            cfg=self.cfg, direction=+1, initial_position=0.0)
                self.vehicles.append(v)
                self._next_vehicle_id += 1
                self._next_spawn_time_up += self.cfg.headway_up_s

            # 下り車両生成
            if t >= self._next_spawn_time_down:
                v = Vehicle(vehicle_id=self._next_vehicle_id, spawn_time=t,
                            cfg=self.cfg, direction=-1,
                            initial_position=self.spawn_position_down_m)
                self.vehicles.append(v)
                self._next_vehicle_id += 1
                self._next_spawn_time_down += self.cfg.headway_down_s

            # 全アクティブ車両を前方から順に更新
            # 上り: position 降順（前方 = 大きい方）
            # 下り: position 昇順（前方 = 小さい方）
            active = [v for v in self.vehicles if not v.is_finished]
            active_up = sorted([v for v in active if v.direction == +1],
                               key=lambda v: v.position, reverse=True)
            active_down = sorted([v for v in active if v.direction == -1],
                                 key=lambda v: v.position, reverse=False)

            # リードをプリコンピュート
            # 更新ループ開始前に全車両の先行車を一括計算することで、
            # 同一ステップ内で前方車が終点を通過・削除されても後続車が先行車を見失わない
            precomputed_leads: dict[int, Optional[Vehicle]] = {
                v.vehicle_id: self._get_lead_vehicle(v)
                for v in active_up + active_down
            }

            newly_finished: list[Vehicle] = []
            for vehicle in active_up + active_down:
                lead = precomputed_leads[vehicle.vehicle_id]
                sig = self._get_next_signal(vehicle)
                vehicle.update(dt, t, lead, sig, C)

                # 完走判定（ループ中はリストを変更せず収集のみ）
                if vehicle.direction == +1 and vehicle.position >= self.end_distance_up_m:
                    vehicle.arrival_time = t + dt
                    newly_finished.append(vehicle)
                elif vehicle.direction == -1 and vehicle.position <= self.end_distance_down_m:
                    vehicle.arrival_time = t + dt
                    newly_finished.append(vehicle)

            # ループ完了後に完走車両を一括削除・移動
            for vehicle in newly_finished:
                self.vehicles.remove(vehicle)
                self.finished_vehicles.append(vehicle)

                # 上り・下りそれぞれ最初の完走車両の到着時刻をウォームアップ終了時刻として記録
                if vehicle.direction == +1 and self._warmup_end_time_up is None:
                    self._warmup_end_time_up = vehicle.arrival_time
                    if not silent:
                        print(f"  [t={vehicle.arrival_time:.1f}s] 上り ウォームアップ終了 "
                              f"(ID={vehicle.vehicle_id})")
                elif vehicle.direction == -1 and self._warmup_end_time_down is None:
                    self._warmup_end_time_down = vehicle.arrival_time
                    if not silent:
                        print(f"  [t={vehicle.arrival_time:.1f}s] 下り ウォームアップ終了 "
                              f"(ID={vehicle.vehicle_id})")

            # 浮動小数点誤差の蓄積防止
            t = round(t + dt, 10)

    def _compute_first_inx_delay(self, vehicle: Vehicle) -> float:
        """
        第1交差点での遅れを算出する。

        第1交差点（上り: intersections[0]、下り: intersections[-1]）の停止線を
        通過するまでの遅れ。停止線上の待機時間だけでなく、停止線手前の
        待ち行列での停止時間も含む。

        Parameters
        ----------
        vehicle : Vehicle
            対象車両（完走済み）。

        Returns
        -------
        float
            第1交差点での遅れ [秒]。停止線を未通過の場合は 0.0。
        """
        d = vehicle.direction
        stop_line = (
            self.intersections[0].distance_m if d == +1
            else self.intersections[-1].distance_m
        )

        # 理想通過時刻: 信号なしで v_free のまま走行した場合に停止線を越える時刻
        initial_pos = vehicle.trajectory[0][1]
        ideal_pass_time = (
            vehicle.spawn_time + abs(stop_line - initial_pos) / self.cfg.v_free_ms
        )

        # 実際の通過時刻: 軌跡で初めて停止線を「越えた」ステップの時刻
        threshold = 1e-3
        actual_pass_time = None
        for t, pos in vehicle.trajectory:
            if (pos - stop_line) * d > threshold:
                actual_pass_time = t
                break

        if actual_pass_time is None:
            return 0.0

        return max(0.0, actual_pass_time - ideal_pass_time)

    def compute_delays(self) -> pd.DataFrame:
        """
        完走車両全体の遅延時間を算出し DataFrame として返す。

        silent フラグとは無関係にコンソール出力を行う
        （最適化完了後の最終評価でのみ呼ばれる想定）。

        Returns
        -------
        pd.DataFrame
            車両ごとの遅延情報を格納した DataFrame。
        """
        records: list[dict] = []
        for v in self.finished_vehicles:
            actual_tt = v.arrival_time - v.spawn_time
            total_delay = actual_tt - self.ideal_travel_time_s
            first_inx_delay = self._compute_first_inx_delay(v)
            system_delay = total_delay - first_inx_delay

            warmup_end = (
                self._warmup_end_time_up if v.direction == +1
                else self._warmup_end_time_down
            )
            is_warmup = warmup_end is not None and v.spawn_time < warmup_end

            records.append({
                "vehicle_id": v.vehicle_id,
                "direction": "up" if v.direction == +1 else "down",
                "spawn_time_s": v.spawn_time,
                "arrival_time_s": v.arrival_time,
                "ideal_travel_time_s": self.ideal_travel_time_s,
                "actual_travel_time_s": actual_tt,
                "total_delay_s": total_delay,
                "first_inx_delay_s": first_inx_delay,
                "delay_s": system_delay,
                "is_warmup": is_warmup,
            })

        df = pd.DataFrame(records)

        # サマリを文字列化してコンソール出力し、ファイル出力用に属性へ保持する
        self.delay_summary_text = self._format_delay_summary(df)
        print(self.delay_summary_text)
        return df

    def _format_delay_summary(self, df: pd.DataFrame) -> str:
        """
        系統遅れ解析結果を整形した文字列として返す。

        Parameters
        ----------
        df : pd.DataFrame
            compute_delays() で生成した DataFrame。

        Returns
        -------
        str
            コンソール出力・ファイル出力に共通で用いるサマリ文字列。
        """
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("【系統遅れ解析結果】")
        for direction, label in [("up", "上り"), ("down", "下り")]:
            sub = df[df["direction"] == direction]
            steady = sub[~sub["is_warmup"]]
            n_total = len(sub)
            n_warmup = int(sub["is_warmup"].sum()) if n_total > 0 else 0
            n_steady = len(steady)
            mean_first = steady["first_inx_delay_s"].mean() if n_steady > 0 else float("nan")
            mean_delay = steady["delay_s"].mean() if n_steady > 0 else float("nan")
            lines.append("")
            lines.append(f"  [{label}]")
            lines.append(f"    総完走車両数           : {n_total} 台")
            lines.append(f"    ウォームアップ除外車両 : {n_warmup} 台")
            lines.append(f"    定常状態車両数         : {n_steady} 台")
            lines.append(f"    第1交差点平均遅れ      : {mean_first:.2f} 秒/台")
            lines.append(f"    平均系統遅れ（除外後） : {mean_delay:.2f} 秒/台")
        lines.append("=" * 60)
        return "\n".join(lines)
