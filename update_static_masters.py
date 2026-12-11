r"""
update_static_masters.py
📊 最新レースデータベース (D:\BOAT2504_Base_line\BOAT2504_DB\boatrace.db 優先) から
推論用外部マスタテーブルを一括集計・アトミック更新するスクリプト

【更新ロジック】:
- データベース優先順位:
  1. D:\BOAT2504_Base_line\BOAT2504_DB\boatrace.db (最新2026年10月まで入っている本体DB)
  2. d:\BOAT2512_AntiGravity_2_ana\boatrace.db (ローカルDB)
- 直近の確定着順データ（2023年〜2026年最新）を直接走査・集計:
  1. venue_frame_bias.csv    : 各会場・枠番ごとの実戦1着出現率（バイアス）を動的集計
  2. static_venue_course.csv : 各会場・進入コースごとの1〜6着率を実戦データから動的集計
  3. racer_st_stats.csv      : 直近実戦データから選手ごとのST標準偏差を動的算出
  4. static_racer_course.csv : 選手×コース別実績マスタ
  5. static_racer_venue.csv  : 選手×会場別相性マスタ
  6. static_racer_params.csv : 選手基本パラメータ
"""

import os
import sys
import time
import shutil
import sqlite3
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DATA_DIR = os.path.join(BASE_DIR, 'app_data')

# 大元の親DBを第1優先に設定
DB_CANDIDATES = [
    r'D:\BOAT2504_Base_line\BOAT2504_DB\boatrace.db',
    os.path.join(BASE_DIR, 'boatrace.db')
]

def get_db_path() -> str:
    for p in DB_CANDIDATES:
        if os.path.exists(p):
            return p
    return os.path.join(BASE_DIR, 'boatrace.db')

def atomic_save_csv(df: pd.DataFrame, target_path: str):
    """書き込み途中の破損を防ぐアトミック更新（一時ファイル作成後に置換）"""
    tmp_path = target_path + '.tmp'
    df.to_csv(tmp_path, index=False)
    if os.path.exists(target_path):
        backup_path = target_path + '.bak'
        shutil.copy2(target_path, backup_path)
    shutil.move(tmp_path, target_path)

def update_all_masters(db_path: str = None) -> dict:
    t_start = time.time()
    db_file = db_path or get_db_path()
    if not os.path.exists(db_file):
        raise FileNotFoundError(f"データベースが見つかりません: {db_file}")

    print("=" * 85)
    print(" 🔄 【外部マスタデータ一括集計・動的更新】 (update_static_masters.py)")
    print("=" * 85)
    print(f"  ・参照データベース : {db_file}")
    print(f"  ・保存先フォルダ   : {APP_DATA_DIR}")
    print("-" * 85)

    os.makedirs(APP_DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(f"file:///{os.path.abspath(db_file).replace(os.sep, '/')}?mode=ro", uri=True)

    summary = {}

    try:
        # -------------------------------------------------------------
        # 1. 基礎マスタ: static_racer_course.csv & static_racer_venue.csv
        # -------------------------------------------------------------
        print("\n[1/5] 選手×コース別実績 (static_racer_course.csv) を抽出中...", end=" ", flush=True)
        t0 = time.time()
        query_rcs = """
        SELECT 
            rcs.RacerID, rcs.Course, rcs.RacesRun, rcs.Wins, 
            rcs.FirstPlaceRate, rcs.QuinellaRate, rcs.TrifectaRate, 
            rcs.AvgStartTiming, rcs.AvgStartRank,
            COALESCE(wt.Nige, 0) as Nige,
            COALESCE(wt.Makuri, 0) as Makuri,
            COALESCE(wt.Sashi, 0) as Sashi,
            COALESCE(wt.Makurizashi, 0) as Makurizashi
        FROM Racer_CourseStats rcs
        LEFT JOIN Racer_CourseWinTech wt
            ON rcs.RacerID = wt.RacerID AND rcs.Course = wt.Course
        """
        df_rcs = pd.read_sql(query_rcs, conn)
        target_rcs = os.path.join(APP_DATA_DIR, 'static_racer_course.csv')
        atomic_save_csv(df_rcs, target_rcs)
        summary['static_racer_course.csv'] = len(df_rcs)
        print(f"完了! ({len(df_rcs):,} 行, {time.time()-t0:.2f}秒)")

        print("[2/5] 選手×会場別相性 (static_racer_venue.csv) を抽出・会場コード正規化中...", end=" ", flush=True)
        t0 = time.time()
        query_rvs = "SELECT RacerID, Venue, Appearances, RacesRun, Wins, WinRate, FirstPlaceRate, QuinellaRate, TrifectaRate, Finals, Championships, AvgStartTiming FROM Racer_VenueStats"
        df_rvs = pd.read_sql(query_rvs, conn)
        venue_name_to_int = {
            '桐生': 1, '戸田': 2, '江戸川': 3, '平和島': 4, '多摩川': 5,
            '浜名湖': 6, '蒲郡': 7, '常滑': 8, '津': 9, '三国': 10,
            'びわこ': 11, '住之江': 12, '尼崎': 13, '鳴門': 14, '丸亀': 15,
            '児島': 16, '宮島': 17, '徳山': 18, '下関': 19, '若松': 20,
            '芦屋': 21, '福岡': 22, '唐津': 23, '大村': 24
        }
        v_num = pd.to_numeric(df_rvs['Venue'], errors='coerce')
        v_mapped = df_rvs['Venue'].astype(str).str.strip().map(venue_name_to_int)
        df_rvs['Venue'] = v_num.fillna(v_mapped).fillna(0).astype(int)
        df_rvs = df_rvs[df_rvs['Venue'] > 0].sort_values(['RacerID', 'Venue', 'RacesRun'], ascending=[True, True, False])
        df_rvs = df_rvs.drop_duplicates(subset=['RacerID', 'Venue'], keep='first').reset_index(drop=True)
        target_rvs = os.path.join(APP_DATA_DIR, 'static_racer_venue.csv')
        atomic_save_csv(df_rvs, target_rvs)
        summary['static_racer_venue.csv'] = len(df_rvs)
        print(f"完了! ({len(df_rvs):,} 行, {time.time()-t0:.2f}秒)")

        # -------------------------------------------------------------
        # 2. 直近確定着順データ（2023〜最新）のストリーム集計
        #    -> venue_frame_bias, static_venue_course, racer_st_stats を一網打尽に動的計算
        # -------------------------------------------------------------
        print("[3/5] 直近確定着順データから [枠番バイアス / 会場コース着順率 / 選手ST偏差] を動的集計中...", end=" ", flush=True)
        t0 = time.time()

        # 2023年以降のレース一覧をロード
        df_races = pd.read_sql("SELECT race_id, venue_code FROM races WHERE race_date >= '2023-01-01' AND is_cancelled = 0", conn)
        race_venue_map = dict(zip(df_races['race_id'], df_races['venue_code']))

        cur = conn.cursor()
        bias_counter = {}        # (venue_str, boat_num) -> 1着数
        venue_total_races = {}   # venue_str -> 総レース数
        cr_counter = {}          # (venue_int, course_int, finish_order) -> 件数
        cr_course_total = {}     # (venue_int, course_int) -> コース別総出走数
        st_values_by_racer = {}  # racer_id -> [stiming, ...]

        cur.execute("SELECT race_id, racer_id, boat_number, entry_course, finish_order, start_timing FROM results WHERE finish_order BETWEEN 1 AND 6")
        chunk_size = 200000

        while True:
            rows = cur.fetchmany(chunk_size)
            if not rows:
                break
            for rid, racer_id, bnum, ecourse, forder, stiming in rows:
                vcode = race_venue_map.get(rid)
                if vcode is not None:
                    v_int = int(vcode)
                    v_str = f"{v_int:02d}"

                    # 枠番バイアス (1着出現数)
                    if forder == 1 and 1 <= bnum <= 6:
                        bias_counter[(v_str, bnum)] = bias_counter.get((v_str, bnum), 0) + 1
                        venue_total_races[v_str] = venue_total_races.get(v_str, 0) + 1

                    # コース別着順率 (1〜6着)
                    if ecourse is not None and 1 <= ecourse <= 6 and 1 <= forder <= 6:
                        cr_counter[(v_int, ecourse, forder)] = cr_counter.get((v_int, ecourse, forder), 0) + 1
                        cr_course_total[(v_int, ecourse)] = cr_course_total.get((v_int, ecourse), 0) + 1

                    # ST標準偏差
                    if stiming is not None and 0 < stiming < 1.0:
                        if racer_id not in st_values_by_racer:
                            st_values_by_racer[racer_id] = []
                        st_values_by_racer[racer_id].append(stiming)

        # -------------------------------------------------------------
        # 3. venue_frame_bias.csv の動的構築 & 保存
        # -------------------------------------------------------------
        bias_rows = []
        for v in range(1, 25):
            v_str = f"{v:02d}"
            v_tot = max(venue_total_races.get(v_str, 1), 1)
            for b in range(1, 7):
                wins = bias_counter.get((v_str, b), 0)
                win_rate = wins / v_tot
                bias_rows.append({
                    'venue_code': v_str,
                    'boat_number': b,
                    'venue_frame_win_rate': round(win_rate, 4)
                })
        df_bias = pd.DataFrame(bias_rows)
        target_bias = os.path.join(APP_DATA_DIR, 'venue_frame_bias.csv')
        atomic_save_csv(df_bias, target_bias)
        summary['venue_frame_bias.csv'] = len(df_bias)

        # -------------------------------------------------------------
        # 4. static_venue_course.csv の動的構築 & 保存
        # -------------------------------------------------------------
        cr_rows = []
        for v in range(1, 25):
            for c in range(1, 7):
                c_tot = max(cr_course_total.get((v, c), 1), 1)
                row_dict = {'venue_code': v, 'course_number': c}
                for f in range(1, 7):
                    cnt = cr_counter.get((v, c, f), 0)
                    rate_pct = round(cnt / c_tot * 100.0, 1)
                    if f == 1: row_dict['rate_1st'] = rate_pct
                    elif f == 2: row_dict['rate_2nd'] = rate_pct
                    elif f == 3: row_dict['rate_3rd'] = rate_pct
                    elif f == 4: row_dict['rate_4th'] = rate_pct
                    elif f == 5: row_dict['rate_5th'] = rate_pct
                    elif f == 6: row_dict['rate_6th'] = rate_pct
                cr_rows.append(row_dict)
        df_cr = pd.DataFrame(cr_rows)
        target_cr = os.path.join(APP_DATA_DIR, 'static_venue_course.csv')
        atomic_save_csv(df_cr, target_cr)
        summary['static_venue_course.csv'] = len(df_cr)

        # -------------------------------------------------------------
        # 5. racer_st_stats.csv の動的構築 & 保存
        # -------------------------------------------------------------
        st_rows = []
        for r_id, val_list in st_values_by_racer.items():
            if len(val_list) >= 2:
                std_val = float(np.std(val_list, ddof=1))
            else:
                std_val = 0.05
            std_val = float(np.clip(std_val, 0.01, 0.20))
            st_rows.append({'racer_id': r_id, 'st_std_dev': round(std_val, 6)})
        df_st_stats = pd.DataFrame(st_rows)
        target_st = os.path.join(APP_DATA_DIR, 'racer_st_stats.csv')
        atomic_save_csv(df_st_stats, target_st)
        summary['racer_st_stats.csv'] = len(df_st_stats)

        print(f"完了! (動的集計完了: {time.time()-t0:.2f}秒)")
        print(f"   -> 枠番バイアス: {len(df_bias)} 件 | 会場コース着順率: {len(df_cr)} 件 | 選手ST偏差: {len(df_st_stats):,} 名")

        # -------------------------------------------------------------
        # 6. static_racer_params.csv (選手総合パラメータ)
        # -------------------------------------------------------------
        print("[4/5] 選手基本パラメータ (static_racer_params.csv) を統合中...", end=" ", flush=True)
        t0 = time.time()
        query_win_tech = """
        SELECT RacerID as racer_id,
               SUM(Nige) as nige_count,
               SUM(Makuri) as makuri_count,
               SUM(Sashi) as sashi_count
        FROM Racer_CourseWinTech
        GROUP BY RacerID
        """
        df_wt = pd.read_sql(query_win_tech, conn)

        query_nat_win = """
        SELECT racer_id, AVG(nat_win_rate) as nat_win_rate
        FROM race_entries
        WHERE nat_win_rate > 0
        GROUP BY racer_id
        """
        df_nw = pd.read_sql(query_nat_win, conn)

        df_params = pd.merge(df_st_stats, df_nw, on='racer_id', how='left')
        df_params['nat_win_rate'] = df_params['nat_win_rate'].fillna(5.00)
        df_params = pd.merge(df_params, df_wt, on='racer_id', how='left')
        df_params['nige_count'] = df_params['nige_count'].fillna(0.0)
        df_params['makuri_count'] = df_params['makuri_count'].fillna(0.0)
        df_params['sashi_count'] = df_params['sashi_count'].fillna(0.0)
        df_params['RacerID'] = df_params['racer_id']

        target_params = os.path.join(APP_DATA_DIR, 'static_racer_params.csv')
        atomic_save_csv(df_params, target_params)
        summary['static_racer_params.csv'] = len(df_params)
        print(f"完了! ({len(df_params):,} 選手, {time.time()-t0:.2f}秒)")

    finally:
        conn.close()

    total_time = time.time() - t_start
    print("-" * 85)
    print(f"✨ 全外部マスタデータの更新が正常に完了しました！ (総所要時間: {total_time:.2f} 秒)")
    print("=" * 85)
    return summary

if __name__ == '__main__':
    update_all_masters()
