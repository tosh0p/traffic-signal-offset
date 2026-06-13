from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ヘッドレス環境でも描画できるようにする

import japanize_matplotlib  # noqa: F401  （日本語フォント設定の副作用インポート）
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import yaml

from optimizer import HillClimbOptimizer, OptimizationProblem
from simulator import GlobalConfig, Intersection, Simulator

# 出力ファイル名のタイムスタンプ書式（YYYYMMDD_hhmmss）
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

# run ディレクトリ内の出力ファイル名（内容が分かる固定名）
TIME_SPACE_DIAGRAM_FILENAME = "time_space_diagram.png"
DELAYS_FILENAME = "delays.parquet"
ANALYSIS_SUMMARY_FILENAME = "analysis_summary.log"
OPTIMIZED_ROUTE_FILENAME = "optimized_route.yaml"
OPTIMIZATION_LOG_FILENAME = "optimization_log.csv"


def parse_args() -> argparse.Namespace:
    """
    コマンドライン引数を解析する。

    Returns
    -------
    argparse.Namespace
        解析済み引数（config / route / mode）。
    """
    parser = argparse.ArgumentParser(
        description="信号オフセット最適化システム",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="システム設定ファイル（base_config.yaml）のパス",
    )
    parser.add_argument(
        "--route",
        required=True,
        help="路線設定ファイル（route.yaml）のパス",
    )
    parser.add_argument(
        "--mode",
        default="evaluate",
        choices=["evaluate", "optimize"],
        help="実行モード（デフォルト: evaluate）",
    )
    return parser.parse_args()


def load_base_config(config_path: str) -> tuple[GlobalConfig, dict]:
    """
    base_config.yaml を読み込み GlobalConfig と optimizer dict を返す。

    Parameters
    ----------
    config_path : str
        base_config.yaml のパス。

    Returns
    -------
    tuple[GlobalConfig, dict]
        (GlobalConfig インスタンス, optimizer セクションの dict)。
    """
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = GlobalConfig(data["global"])
    optimizer_cfg = data.get("optimizer", {})
    return cfg, optimizer_cfg


def load_intersections(route_path: str) -> list[Intersection]:
    """
    route.yaml を読み込み distance_m 昇順の Intersection リストを返す。

    Parameters
    ----------
    route_path : str
        route.yaml のパス。

    Returns
    -------
    list[Intersection]
        distance_m 昇順にソートした交差点リスト。
    """
    with open(route_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    rows = sorted(data["intersections"], key=lambda r: r["distance_m"])
    return [
        Intersection(
            r["id"],
            float(r["distance_m"]),
            float(r["green_time_s"]),
            float(r["offset_s"]),
        )
        for r in rows
    ]


def validate_optimizer_config(optimizer_cfg: dict) -> None:
    """
    optimizer 設定を起動時に検証する（§7.2 / §6.9）。

    片方のみの weight 指定・n_starts <= 0 はエラー終了。
    step_fine_s >= step_coarse_s は警告を出して続行する。

    Parameters
    ----------
    optimizer_cfg : dict
        base_config.yaml の optimizer セクション。
    """
    weight_up = optimizer_cfg.get("weight_up")
    weight_down = optimizer_cfg.get("weight_down")
    if (weight_up is None) != (weight_down is None):
        sys.exit(
            "エラー: weight_up と weight_down は両方指定するか両方省略してください"
            "（片方のみの指定は不可）。"
        )

    n_starts = optimizer_cfg.get("n_starts", 1)
    if int(n_starts) <= 0:
        sys.exit(f"エラー: n_starts は正の整数である必要があります（指定値: {n_starts}）。")

    step_coarse = optimizer_cfg.get("step_coarse_s")
    step_fine = optimizer_cfg.get("step_fine_s")
    if step_coarse is not None and step_fine is not None:
        if float(step_fine) >= float(step_coarse):
            warnings.warn(
                f"step_fine_s ({step_fine}) >= step_coarse_s ({step_coarse}) です。"
                "2段階探索の意図に反する可能性があります。",
                UserWarning,
            )


def generate_timestamp() -> str:
    """
    現在時刻から YYYYMMDD_hhmmss 形式のタイムスタンプ文字列を返す。

    Returns
    -------
    str
        タイムスタンプ文字列。
    """
    return datetime.now().strftime(TIMESTAMP_FORMAT)


def create_run_dir(route_path: str, timestamp: str) -> Path:
    """
    results/{route_stem}/run_{timestamp}/ ディレクトリを作成しパスを返す。

    試行ごとに独立した run ディレクトリを作成し、設定スナップショットと
    出力一式をまとめる。

    Parameters
    ----------
    route_path : str
        route.yaml のパス。route_stem の決定に使用する。
    timestamp : str
        run ディレクトリ名に用いるタイムスタンプ（YYYYMMDD_hhmmss）。

    Returns
    -------
    Path
        作成した run ディレクトリのパス。
    """
    route_stem = Path(route_path).stem
    run_dir = Path("results") / route_stem / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def snapshot_configs(config_path: str, route_path: str, run_dir: Path) -> None:
    """
    実行時の設定ファイル（base_config・route）を run ディレクトリにコピーする。

    再現性のため、元のファイル名のまま run ディレクトリへスナップショットを残す。

    Parameters
    ----------
    config_path : str
        base_config.yaml のパス。
    route_path : str
        route.yaml のパス。
    run_dir : Path
        コピー先の run ディレクトリ。
    """
    shutil.copy2(config_path, run_dir / Path(config_path).name)
    shutil.copy2(route_path, run_dir / Path(route_path).name)


def plot_time_space_diagram(
    cfg: GlobalConfig,
    sim: Simulator,
    intersections: list[Intersection],
    output_path: Path,
    max_vehicles: int = 0,
) -> None:
    """
    時間空間図（グリーンウェーブ可視化）を描画して保存する。

    縦2段（上段=上り、下段=下り）。赤信号帯・交差点ライン・車両軌跡を描く。

    Parameters
    ----------
    cfg : GlobalConfig
        シミュレーション設定。
    sim : Simulator
        実行済みの Simulator（finished_vehicles・終点座標を参照）。
    intersections : list[Intersection]
        交差点リスト。
    output_path : Path
        保存先 PNG パス。
    max_vehicles : int, optional
        正の値のとき finished_vehicles の先頭 max_vehicles 台のみ描画。デフォルト 0（全車両）。
    """
    C = cfg.common_cycle_length_s
    T_total = cfg.simulation_time_s

    fig, axes = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
    ax_up, ax_down = axes

    margin = 30
    ax_up.set_ylim(0 - margin, sim.end_distance_up_m + margin)
    ax_down.set_ylim(sim.end_distance_down_m - margin, sim.spawn_position_down_m + margin)
    ax_up.set_xlim(0, T_total)

    # 赤信号帯・交差点ライン・ラベル（両図に共通）
    for ax in (ax_up, ax_down):
        for inx in intersections:
            t = 0.0
            while t < T_total:
                red_start = t + inx.offset_s + inx.green_time_s
                red_end = t + inx.offset_s + C
                rs = max(0.0, min(red_start, T_total))
                re = max(0.0, min(red_end, T_total))
                if re > rs:
                    ax.fill_betweenx(
                        [inx.distance_m - 12, inx.distance_m + 12],
                        rs, re,
                        color="red", alpha=0.30, linewidth=0, zorder=1,
                    )
                t += C
            ax.axhline(y=inx.distance_m, color="gray", linewidth=0.6,
                       linestyle="--", alpha=0.5, zorder=2)
            ax.text(2, inx.distance_m + 8,
                    f"交差点{inx.intersection_id}  offset={inx.offset_s}s",
                    fontsize=8, ha="left", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8), zorder=3)

    # 車両軌跡
    finished = sim.finished_vehicles
    if max_vehicles > 0:
        finished = finished[:max_vehicles]
    for v in finished:
        ts = [p[0] for p in v.trajectory]
        ys = [p[1] for p in v.trajectory]
        if v.direction == +1:
            ax_up.plot(ts, ys, color="steelblue", linewidth=0.7, alpha=0.6, zorder=4)
        else:
            ax_down.plot(ts, ys, color="darkorange", linewidth=0.7, alpha=0.6, zorder=4)

    # 凡例
    red_patch = mpatches.Patch(color="red", alpha=0.35, label="赤信号帯")
    up_line = plt.Line2D([0], [0], color="steelblue", linewidth=1.5, label="上り車両軌跡")
    down_line = plt.Line2D([0], [0], color="darkorange", linewidth=1.5, label="下り車両軌跡")
    ax_up.legend(handles=[red_patch, up_line], loc="upper left", fontsize=9)
    ax_down.legend(handles=[red_patch, down_line], loc="upper left", fontsize=9)

    # 軸ラベル
    ax_up.set_ylabel("位置 [m]")
    ax_down.set_ylabel("位置 [m]")
    ax_down.set_xlabel("時間 [s]")
    ax_up.set_title("上り", loc="right", fontsize=10)
    ax_down.set_title("下り", loc="right", fontsize=10)

    # タイトル
    fig.suptitle(
        f"時間空間図（グリーンウェーブ可視化）\n"
        f"v_free={cfg.v_free_kmh} km/h  C={C} s  "
        f"上り={cfg.flow_rate_vph} vph  下り={cfg.flow_rate_downbound_vph} vph",
        fontsize=13,
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_evaluate(
    cfg: GlobalConfig,
    intersections: list[Intersection],
    run_dir: Path,
) -> None:
    """
    evaluate モードの処理（§7.3）。

    設定値のままシミュレーションを実行し、遅れ解析・時間空間図・Parquet を出力する。

    Parameters
    ----------
    cfg : GlobalConfig
        シミュレーション設定。
    intersections : list[Intersection]
        交差点リスト。
    run_dir : Path
        出力先の run ディレクトリ。
    """
    sim = Simulator(cfg, intersections)
    sim.run(silent=False)
    df = sim.compute_delays()

    png_path = run_dir / TIME_SPACE_DIAGRAM_FILENAME
    parquet_path = run_dir / DELAYS_FILENAME
    log_path = run_dir / ANALYSIS_SUMMARY_FILENAME

    plot_time_space_diagram(cfg, sim, intersections, png_path)
    df.to_parquet(parquet_path)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(sim.delay_summary_text + "\n")

    print()
    print("出力ファイル:")
    print(f"  時間空間図     : {png_path}")
    print(f"  遅れ DataFrame : {parquet_path}")
    print(f"  解析結果ログ   : {log_path}")


def _fmt_num(value: float) -> str:
    """整数値は int、非整数は float の文字列表現を返す（YAML出力用）。"""
    return str(int(value)) if float(value).is_integer() else str(value)


def write_optimized_route(
    intersections: list[Intersection],
    best_offsets: list[float],
    best_objective: float,
    algorithm: str,
    output_path: Path,
) -> None:
    """
    最適化済み route YAML を書き出す（§4.3）。

    元の route 構成をベースに offset_s を最良値で上書きし、
    ファイル先頭にメタ情報をコメントとして付与する。

    Parameters
    ----------
    intersections : list[Intersection]
        交差点リスト（id / distance_m / green_time_s を流用）。
    best_offsets : list[float]
        交差点順の最良オフセット。
    best_objective : float
        最良目的関数値 [秒/台]。
    algorithm : str
        アルゴリズム識別子。
    output_path : Path
        保存先 YAML パス。
    """
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Auto-generated by optimizer.py",
        f"# Algorithm : {algorithm}",
        f"# Generated : {generated}",
        f"# Objective : {best_objective:.2f} s/veh",
        "intersections:",
    ]
    for i, inx in enumerate(intersections):
        comment = "固定（基準点）" if i == 0 else "最適化結果"
        lines.append(f"  - id: {inx.intersection_id}")
        lines.append(f"    distance_m: {_fmt_num(inx.distance_m)}")
        lines.append(f"    green_time_s: {_fmt_num(inx.green_time_s)}")
        # offset_s は §4.3 の例に合わせ float 表記（0.0 / 30.0）で出力する
        lines.append(f"    offset_s: {float(best_offsets[i])}        # {comment}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_optimize(
    cfg: GlobalConfig,
    intersections: list[Intersection],
    optimizer_cfg: dict,
    run_dir: Path,
) -> None:
    """
    optimize モードの処理（§7.4）。

    ヒルクライム法でオフセットを最適化し、最良解で最終評価を行い、
    最適化済み route / 試行ログ / 時間空間図 / 遅れ DataFrame を出力する。

    Parameters
    ----------
    cfg : GlobalConfig
        シミュレーション設定。
    intersections : list[Intersection]
        交差点リスト。
    optimizer_cfg : dict
        optimizer セクションの dict。
    run_dir : Path
        出力先の run ディレクトリ。
    """
    weight_up = optimizer_cfg.get("weight_up")
    weight_down = optimizer_cfg.get("weight_down")

    problem = OptimizationProblem(cfg, intersections, weight_up, weight_down)
    optimizer = HillClimbOptimizer(cfg, optimizer_cfg)
    result = optimizer.optimize(problem)

    # 最良オフセットで最終評価（フル設定・出力抑制なし）
    best_intersections = [
        Intersection(
            inx.intersection_id,
            inx.distance_m,
            inx.green_time_s,
            result.best_offsets[i],
        )
        for i, inx in enumerate(intersections)
    ]
    sim = Simulator(cfg, best_intersections)
    print()
    print("最良オフセットによる最終評価:")
    sim.run(silent=False)
    df = sim.compute_delays()

    algo = optimizer.algorithm_name
    yaml_path = run_dir / OPTIMIZED_ROUTE_FILENAME
    csv_path = run_dir / OPTIMIZATION_LOG_FILENAME
    png_path = run_dir / TIME_SPACE_DIAGRAM_FILENAME
    parquet_path = run_dir / DELAYS_FILENAME
    log_path = run_dir / ANALYSIS_SUMMARY_FILENAME

    write_optimized_route(
        best_intersections, result.best_offsets, result.best_objective, algo, yaml_path
    )
    result.log.to_csv(csv_path, index=False)
    plot_time_space_diagram(cfg, sim, best_intersections, png_path)
    df.to_parquet(parquet_path)
    # 最適化結果サマリ + 最終評価の系統遅れ解析結果を .log に保存
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(optimizer.result_summary_text + "\n\n")
        f.write(sim.delay_summary_text + "\n")

    print()
    print("出力ファイル:")
    print(f"  最適化済み route : {yaml_path}")
    print(f"  試行過程ログ     : {csv_path}")
    print(f"  時間空間図       : {png_path}")
    print(f"  遅れ DataFrame   : {parquet_path}")
    print(f"  解析結果ログ     : {log_path}")


def main() -> None:
    """エントリーポイント。引数解析・設定読み込み・モード分岐を行う。"""
    args = parse_args()

    cfg, optimizer_cfg = load_base_config(args.config)
    intersections = load_intersections(args.route)
    validate_optimizer_config(optimizer_cfg)

    timestamp = generate_timestamp()
    run_dir = create_run_dir(args.route, timestamp)
    snapshot_configs(args.config, args.route, run_dir)
    print(f"run ディレクトリ: {run_dir}")
    print(f"  設定スナップショット: {Path(args.config).name} / {Path(args.route).name}")

    if args.mode == "evaluate":
        run_evaluate(cfg, intersections, run_dir)
    else:
        run_optimize(cfg, intersections, optimizer_cfg, run_dir)


if __name__ == "__main__":
    main()
