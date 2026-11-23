"""
evaluate.py  --  Local evaluation script for the ADB Vector Search project.

Reproduces the exact scoring methodology from the Project Document:
  - Runs 500 queries at each of your 7 knob values
  - Measures Recall@10 against brute-force ground truth
  - Computes cost per query:  cost = bytes_read + 100 * dist_bytes / 256
  - Evaluates against the 7 fixed recall targets (0.75 .. 0.99)
  - Reports peak memory and per-query time
  - Computes the final logarithmic score
  - Saves comprehensive evaluation results to an Excel (.xlsx) file in results/

Usage:
    python evaluate.py --experiment-name my_experiment

Optional flags:
    --experiment-name, --exp-name  Name of the experiment (default: exp_YYYYMMDD_HHMMSS)
    --output-dir                   Folder to save Excel report (default: results)
    --db-path                      Path to the database file   (default: OpenSubtitles_en_20M_emb_64.dat)
    --query-path                   Path to the test queries    (default: test_1234_500_emb_64.dat)
    --ground-truth                 Path to ground truth .npy   (default: ground_truth_top10.npy)
    --knob-values                  Comma-separated knob values (default: 0,1,3,7,15,31,63)

Example:
    python evaluate.py --experiment-name ivf_sq8_exp1 --knob-values "5,10,20,40,80,150,300"
"""

import argparse
import os
import sys
import time
import tracemalloc

# Ensure safe UTF-8 output on Windows terminals
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np

# ── Project constants ────────────────────────────────────────────────────────
DIMENSION = 64
FLOAT32_SIZE = np.dtype(np.float32).itemsize
ROW_BYTES = DIMENSION * FLOAT32_SIZE                   # 256 bytes
C = 100                                                 # cost exchange rate
FLOAT32_VECTOR_BYTES = 256
RECALL_TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
BRUTE_FORCE_PENALTY = 7.12e9                            # cost of brute force
MEMORY_LIMIT_MB = 200
TIME_LIMIT_SEC = 3.0

# ── File paths ───────────────────────────────────────────────────────────────
DB_PATH = "OpenSubtitles_en_20M_emb_64.dat"
QUERY_PATH = "test_1234_500_emb_64.dat"
GROUND_TRUTH_PATH = "ground_truth_top10.npy"


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results, truth) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


def run_one_knob_value(db, queries, knob, ground_truth, top_k=10):
    """
    Runs all queries at a single knob value and returns metrics.
    Tracks peak memory during retrieval.
    """
    num_queries = len(queries)

    # Start memory tracking
    tracemalloc.start()

    t0 = time.time()
    results, total_bytes_read, total_dist_bytes = db.retrieve(queries, knob, top_k)
    elapsed = time.time() - t0

    # Capture peak memory
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak / (1024 * 1024)
    time_per_query = elapsed / num_queries
    cost_per_query = total_cost(total_bytes_read, total_dist_bytes) / num_queries
    recall = recall_at_k(results, ground_truth)

    return {
        "knob": knob,
        "recall": recall,
        "cost_per_query": cost_per_query,
        "total_bytes_read": total_bytes_read,
        "total_dist_bytes": total_dist_bytes,
        "peak_memory_mb": peak_mb,
        "total_time_s": elapsed,
        "time_per_query_s": time_per_query,
        "memory_ok": peak_mb <= MEMORY_LIMIT_MB,
        "time_ok": time_per_query <= TIME_LIMIT_SEC,
    }


def compute_final_score(runs):
    """
    Computes the final score using the 7 recall targets.
    For each target T, finds the cheapest VALID run with recall >= T.
    Returns the score table and the final averaged score.
    """
    score_table = []

    for target in RECALL_TARGETS:
        # Find all valid runs that meet this recall target
        eligible = [r for r in runs
                    if r["recall"] >= target and r["memory_ok"] and r["time_ok"]]

        if eligible:
            best = min(eligible, key=lambda r: r["cost_per_query"])
            cost = best["cost_per_query"]
            v = 10 * np.log10(cost)
            score_table.append({
                "target": target,
                "best_run_knob": best["knob"],
                "best_run_recall": best["recall"],
                "cost_per_query": cost,
                "v": v,
                "reached": True,
            })
        else:
            v = 10 * np.log10(BRUTE_FORCE_PENALTY)
            score_table.append({
                "target": target,
                "best_run_knob": None,
                "best_run_recall": None,
                "cost_per_query": BRUTE_FORCE_PENALTY,
                "v": v,
                "reached": False,
            })

    final_score = np.mean([s["v"] for s in score_table])
    return score_table, final_score


def save_results_to_excel(experiment_name: str, runs: list, score_table: list,
                          final_score: float, output_dir: str = "results") -> str:
    """
    Saves evaluation results into a formatted Excel (.xlsx) file in output_dir.
    Sheet 1: 'Summary & Results' contains:
      - Title & Experiment Metadata (Name, Date, Final Score, Targets Reached)
      - Full 'RUNS SUMMARY' table (Run, Knob, Recall@10, Cost/Query, 10*log10(cost), Memory MB, Time s/q, Valid)
      - Full 'SCORE TABLE' (7 Fixed Recall Targets: 0.75 .. 0.99)
    Sheet 2: 'Detailed Metrics' contains:
      - Full metric breakdown (Total Bytes Read, Total Dist Bytes, Total Time, Memory OK, Time OK)
    """
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    os.makedirs(output_dir, exist_ok=True)
    clean_name = experiment_name.strip()
    if not clean_name.lower().endswith(".xlsx"):
        filename = f"{clean_name}.xlsx"
    else:
        filename = clean_name
    file_path = os.path.join(output_dir, filename)

    targets_reached = sum(1 for s in score_table if s["reached"])
    missed_targets = [s["target"] for s in score_table if not s["reached"]]

    wb = openpyxl.Workbook()

    # ── Sheet 1: Summary & Results ───────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "Summary & Results"

    # Styling palette
    title_font = Font(name="Calibri", size=14, bold=True, color="1F497D")
    section_font = Font(name="Calibri", size=12, bold=True, color="1F497D")
    meta_key_font = Font(name="Calibri", size=11, bold=True, color="333333")
    meta_val_font = Font(name="Calibri", size=11, bold=False, color="000000")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    pass_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
    fail_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    valid_font = Font(name="Calibri", size=11, bold=True, color="385723")
    invalid_font = Font(name="Calibri", size=11, bold=True, color="C00000")
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )

    # Title & Metadata
    ws1.append(["Vector Search Evaluation Report"])
    ws1["A1"].font = title_font

    meta_rows = [
        ("Experiment Name:", clean_name.replace(".xlsx", "")),
        ("Timestamp:", time.strftime("%Y-%m-%d %H:%M:%S")),
        ("Final Score (lower is better):", round(float(final_score), 3)),
        ("Recall Targets Reached:", f"{targets_reached} / {len(score_table)}"),
        ("Missed Targets:", str(missed_targets) if missed_targets else "None (All Reached)"),
    ]
    for label, val in meta_rows:
        ws1.append([label, val])
        ws1.cell(row=ws1.max_row, column=1).font = meta_key_font
        ws1.cell(row=ws1.max_row, column=2).font = meta_val_font

    ws1.append([])  # Spacer

    # ── 1. RUNS SUMMARY Table ────────────────────────────────────────────────
    ws1.append(["RUNS SUMMARY"])
    ws1.cell(row=ws1.max_row, column=1).font = section_font

    runs_headers = [
        "Run", "Knob", "Recall@10", "Cost/Query", "10*log10(cost)", "Memory MB", "Time s/q", "Valid"
    ]
    ws1.append(runs_headers)
    runs_hdr_row = ws1.max_row
    for col_idx in range(1, len(runs_headers) + 1):
        cell = ws1.cell(row=runs_hdr_row, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for i, r in enumerate(runs):
        log_cost = 10 * np.log10(r["cost_per_query"]) if r["cost_per_query"] > 0 else 0
        valid = r["memory_ok"] and r["time_ok"]
        ws1.append([
            i + 1,
            r["knob"],
            round(float(r["recall"]), 4),
            round(float(r["cost_per_query"]), 0),
            round(float(log_cost), 3),
            round(float(r["peak_memory_mb"]), 1),
            round(float(r["time_per_query_s"]), 3),
            "✓" if valid else "✗"
        ])
        row_idx = ws1.max_row
        row_fill = pass_fill if valid else fail_fill
        for c in range(1, len(runs_headers) + 1):
            cell = ws1.cell(row=row_idx, column=c)
            cell.border = thin_border
            cell.fill = row_fill
            if c in (1, 2):
                cell.alignment = Alignment(horizontal="center")
            elif c == 3:
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '0.0000'
            elif c == 4:
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '#,##0'
            elif c in (5, 6, 7):
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '0.000' if c in (5, 7) else '0.0'
            elif c == 8:
                cell.alignment = Alignment(horizontal="center")
                cell.font = valid_font if valid else invalid_font

    ws1.append([])  # Spacer

    # ── 2. SCORE TABLE (7 Fixed Recall Targets) ──────────────────────────────
    ws1.append(["SCORE TABLE (7 Fixed Recall Targets)"])
    ws1.cell(row=ws1.max_row, column=1).font = section_font

    target_headers = [
        "Recall Target", "Status", "Cheapest Knob", "Run Recall",
        "Cost / Query", "v = 10*log10(cost)"
    ]
    ws1.append(target_headers)
    target_hdr_row = ws1.max_row
    for col_idx in range(1, len(target_headers) + 1):
        cell = ws1.cell(row=target_hdr_row, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for s in score_table:
        status_str = "REACHED" if s["reached"] else "PENALTY"
        knob_str = f"knob={s['best_run_knob']}" if s["best_run_knob"] is not None else "---"
        recall_val = round(float(s["best_run_recall"]), 4) if s["best_run_recall"] is not None else "---"
        cost_val = round(float(s["cost_per_query"]), 0)
        v_val = round(float(s["v"]), 3)
        ws1.append([s["target"], status_str, knob_str, recall_val, cost_val, v_val])
        row_idx = ws1.max_row
        row_fill = pass_fill if s["reached"] else fail_fill
        for c in range(1, len(target_headers) + 1):
            cell = ws1.cell(row=row_idx, column=c)
            cell.border = thin_border
            cell.fill = row_fill
            if c in (1, 2, 3):
                cell.alignment = Alignment(horizontal="center")
                if c == 1:
                    cell.number_format = '0.00'
            elif c == 4:
                cell.alignment = Alignment(horizontal="right")
                if isinstance(recall_val, float):
                    cell.number_format = '0.0000'
            elif c == 5:
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '#,##0'
            elif c == 6:
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '0.000'

    # ── Sheet 2: Detailed Metrics ────────────────────────────────────────────
    ws2 = wb.create_sheet(title="Detailed Metrics")
    det_headers = [
        "Run", "Knob", "Recall@10", "Cost / Query", "10*log10(cost)",
        "Peak Memory (MB)", "Time / Query (s)", "Total Time (s)",
        "Total Bytes Read", "Total Dist Bytes", "Memory OK", "Time OK", "Valid"
    ]
    ws2.append(det_headers)
    for col_idx in range(1, len(det_headers) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for i, r in enumerate(runs):
        log_cost = 10 * np.log10(r["cost_per_query"]) if r["cost_per_query"] > 0 else 0
        valid = r["memory_ok"] and r["time_ok"]
        ws2.append([
            i + 1,
            r["knob"],
            round(float(r["recall"]), 4),
            round(float(r["cost_per_query"]), 0),
            round(float(log_cost), 3),
            round(float(r["peak_memory_mb"]), 1),
            round(float(r["time_per_query_s"]), 3),
            round(float(r["total_time_s"]), 2),
            int(r["total_bytes_read"]),
            int(r["total_dist_bytes"]),
            "✓" if r["memory_ok"] else "✗",
            "✓" if r["time_ok"] else "✗",
            "✓" if valid else "✗"
        ])
        row_idx = ws2.max_row
        row_fill = pass_fill if valid else fail_fill
        for c in range(1, len(det_headers) + 1):
            cell = ws2.cell(row=row_idx, column=c)
            cell.border = thin_border
            cell.fill = row_fill
            if c in (1, 2):
                cell.alignment = Alignment(horizontal="center")
            elif c == 3:
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '0.0000'
            elif c in (4, 9, 10):
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '#,##0'
            elif c in (5, 6, 7, 8):
                cell.alignment = Alignment(horizontal="right")
                cell.number_format = '0.000' if c in (5, 7) else '0.0'
            else:
                cell.alignment = Alignment(horizontal="center")
                cell.font = valid_font if cell.value == "✓" else invalid_font

    # Auto-adjust column widths for both sheets
    for ws in [ws1, ws2]:
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

    try:
        wb.save(file_path)
    except PermissionError:
        alt_path = os.path.join(output_dir, f"{clean_name}_{time.strftime('%H%M%S')}.xlsx")
        wb.save(alt_path)
        print(f"\n[Notice] '{file_path}' is currently open in Excel. Saved results to '{alt_path}' instead.")
        return alt_path

    return file_path


def print_separator(char="-", width=80):
    print(char * width)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate VecDB solution against ground truth.")
    parser.add_argument("--experiment-name", "--exp-name", default=None,
                        help="Name of the experiment (Excel report will be saved as results/<name>.xlsx).")
    parser.add_argument("--output-dir", default="results",
                        help="Output directory for results (default: results).")
    parser.add_argument("--knob-values", default="0,1,3,7,15,31,63",
                        help="Comma-separated knob values to test (7 values).")
    parser.add_argument("--db-path", default=DB_PATH,
                        help="Path to the database file (default: OpenSubtitles_en_20M_emb_64.dat).")
    parser.add_argument("--query-path", default=QUERY_PATH,
                        help="Path to the test queries (default: test_1234_500_emb_64.dat).")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_PATH,
                        help="Path to ground truth .npy (default: ground_truth_top10.npy).")
    args = parser.parse_args()

    # ── Experiment Name ──────────────────────────────────────────────────────
    exp_name = args.experiment_name
    if not exp_name:
        exp_name = f"experiment_{time.strftime('%Y%m%d_%H%M%S')}"

    # ── Validate files ───────────────────────────────────────────────────────
    for path, label in [(args.db_path, "Database"),
                        (args.query_path, "Query"),
                        (args.ground_truth, "Ground truth")]:
        if not os.path.exists(path):
            print(f"ERROR: {label} file not found: {path}")
            if label == "Ground truth":
                print("Run `python generate_ground_truth.py` first.")
            sys.exit(1)

    # ── Parse knob values ────────────────────────────────────────────────────
    knob_values = [int(x.strip()) for x in args.knob_values.split(",")]
    if len(knob_values) != 7:
        print(f"WARNING: Expected 7 knob values, got {len(knob_values)}. "
              f"Proceeding anyway.")

    # ── Load queries ─────────────────────────────────────────────────────────
    num_queries = os.path.getsize(args.query_path) // ROW_BYTES
    queries = np.memmap(args.query_path, dtype=np.float32, mode="r",
                        shape=(num_queries, DIMENSION))
    queries = np.array(queries)
    print(f"Loaded {num_queries} queries from {args.query_path}")

    # ── Load ground truth ────────────────────────────────────────────────────
    ground_truth = np.load(args.ground_truth)
    print(f"Loaded ground truth: shape {ground_truth.shape}")

    # ── Import and instantiate VecDB ─────────────────────────────────────────
    # Add project directory to path so we can import vec_db
    project_dir = os.path.dirname(os.path.abspath(__file__))
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    from vec_db import VecDB
    db = VecDB(database_file_path=args.db_path, new_db=False)

    # ── Run evaluation ───────────────────────────────────────────────────────
    print_separator("=")
    print("  EVALUATION RESULTS")
    print_separator("=")
    print()

    runs = []
    for i, knob in enumerate(knob_values):
        print(f"[Run {i+1}/7]  knob = {knob}")
        result = run_one_knob_value(db, queries, knob, ground_truth)
        runs.append(result)

        status_flags = []
        if not result["memory_ok"]:
            status_flags.append(f"MEMORY EXCEEDED ({result['peak_memory_mb']:.1f} MB)")
        if not result["time_ok"]:
            status_flags.append(f"TIME EXCEEDED ({result['time_per_query_s']:.3f} s/query)")
        status = "  [!] " + ", ".join(status_flags) if status_flags else "  OK"

        print(f"         Recall@10 = {result['recall']:.4f}    "
              f"Cost/query = {result['cost_per_query']:,.0f}    "
              f"Memory = {result['peak_memory_mb']:.1f} MB    "
              f"Time = {result['time_per_query_s']:.3f} s/q"
              f"{status}")
        print()

    # ── Runs summary table ───────────────────────────────────────────────────
    print_separator("-")
    print("  RUNS SUMMARY")
    print_separator("-")
    print(f"{'Run':>4}  {'Knob':>6}  {'Recall@10':>10}  {'Cost/Query':>14}  "
          f"{'10*log10(cost)':>15}  {'Memory MB':>10}  {'Time s/q':>9}  {'Valid':>6}")
    print_separator("-")
    for i, r in enumerate(runs):
        log_cost = 10 * np.log10(r["cost_per_query"]) if r["cost_per_query"] > 0 else 0
        valid = "OK" if r["memory_ok"] and r["time_ok"] else "FAIL"
        print(f"{i+1:>4}  {r['knob']:>6}  {r['recall']:>10.4f}  "
              f"{r['cost_per_query']:>14,.0f}  {log_cost:>15.3f}  "
              f"{r['peak_memory_mb']:>10.1f}  {r['time_per_query_s']:>9.3f}  "
              f"{valid:>6}")
    print_separator("-")
    print()

    # ── Score table (7 recall targets) ───────────────────────────────────────
    score_table, final_score = compute_final_score(runs)

    print_separator("-")
    print("  SCORE TABLE  (7 Fixed Recall Targets)")
    print_separator("-")
    print(f"{'Target':>8}  {'Cheapest Run':>13}  {'Run Recall':>11}  "
          f"{'Cost/Query':>14}  {'v = 10*log10(cost)':>18}")
    print_separator("-")
    for s in score_table:
        if s["reached"]:
            print(f"{s['target']:>8.2f}  {'knob=' + str(s['best_run_knob']):>13}  "
                  f"{s['best_run_recall']:>11.4f}  {s['cost_per_query']:>14,.0f}  "
                  f"{s['v']:>18.3f}")
        else:
            print(f"{s['target']:>8.2f}  {'PENALTY':>13}  {'---':>11}  "
                  f"{s['cost_per_query']:>14,.0f}  {s['v']:>18.3f}")
    print_separator("-")
    print()

    # ── Final score ──────────────────────────────────────────────────────────
    print_separator("=")
    targets_reached = sum(1 for s in score_table if s["reached"])
    print(f"  FINAL SCORE:  {final_score:.3f}")
    print(f"  Recall targets reached: {targets_reached} / {len(RECALL_TARGETS)}")
    if targets_reached < len(RECALL_TARGETS):
        missed = [s["target"] for s in score_table if not s["reached"]]
        print(f"  Missed targets: {missed}  (each penalized with brute-force cost)")
    print_separator("=")
    print()

    # ── Pass / Fail checks ───────────────────────────────────────────────────
    print("PASS / FAIL CHECKS:")
    all_pass = True
    for i, r in enumerate(runs):
        if not r["memory_ok"]:
            print(f"  [X] Run {i+1} (knob={r['knob']}): MEMORY EXCEEDED "
                  f"({r['peak_memory_mb']:.1f} MB > {MEMORY_LIMIT_MB} MB)")
            all_pass = False
        if not r["time_ok"]:
            print(f"  [X] Run {i+1} (knob={r['knob']}): TIME EXCEEDED "
                  f"({r['time_per_query_s']:.3f} s > {TIME_LIMIT_SEC} s)")
            all_pass = False
    if all_pass:
        print("  OK: All runs passed memory and time limits.")
    print()

    # ── Save Results to Excel ────────────────────────────────────────────────
    excel_path = save_results_to_excel(
        experiment_name=exp_name,
        runs=runs,
        score_table=score_table,
        final_score=final_score,
        output_dir=args.output_dir
    )
    print_separator("=")
    print(f"  Results saved to Excel: {excel_path}")
    print_separator("=")
    print()


if __name__ == "__main__":
    main()
