"""
app_boatrace.py
🚤 BOATRACE AI Quantitative Investment System (v3.3)
- ハイブリッドUI: 【自動運用ダッシュボード】 & 【マニュアル推論】
- Supabase (PostgreSQL 17) リアルタイム連携 (db_manager)
- Gatekeeper (85th percentile 相対評価 / Platt Scaling)
- Extractor (Odds Residual + OddsNormalizer)
- 会場クラスタ別 Benter展開 (d2, d3 自動最適化)
- Markowitz / Fractional Kelly ポートフォリオ最適化
"""

import os
import sys

# Ensure repository root and current directory are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for p in [CURRENT_DIR, PARENT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Force single thread to prevent Streamlit Cloud crashes (OpenMP)
os.environ['OMP_NUM_THREADS'] = '1'

import streamlit as st

import pandas as pd
import numpy as np
import lightgbm as lgb
import requests
from bs4 import BeautifulSoup
import datetime
import re
import time
import itertools
import json
from typing import Dict, List, Tuple, Optional, Any


from odds_normalizer import probs_to_init_scores
from probability_calibration import (
    calculate_benter_probs,
    calculate_plackett_luce_probs,
    load_probability_config,
    get_default_calibrator,
    get_cluster_benter_params,
    load_benter_cluster_config
)
import importlib
from portfolio_optimizer import (
    PortfolioOptimizer,
    load_correlation_mask,
    calculate_value_cluster_dutching_bets,
    calculate_ev_filtered_gogo_dutching
)
try:
    from catboost import CatBoostClassifier, Pool as CatBoostPool
    _HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    CatBoostPool = None
    _HAS_CATBOOST = False
import db_manager
try:
    importlib.reload(db_manager)
except Exception:
    pass


# Page Config
st.set_page_config(
    page_title="BOATRACE AI Dual Quant System",
    page_icon="🚤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Rich Dark Theme with sleek accents)
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.01));
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    .investment-card {
        background: linear-gradient(135deg, rgba(0, 230, 118, 0.08), rgba(0, 200, 83, 0.02));
        border: 1.5px solid #00E676;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 6px 20px rgba(0, 230, 118, 0.15);
    }
    .badge-win {
        background-color: #00c853;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .badge-skip {
        background-color: #ff9100;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .badge-cluster1 {
        background-color: #d50000;
        color: white;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85em;
    }
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

MODEL_HONMEI_PATH = 'model_honmei.txt'
MODEL_RESIDUAL_PATH = 'model_residual.txt'
MODEL_2ND_PATH = 'model_2nd.txt'
MODEL_3RD_PATH = 'model_3rd.txt'
MODEL_RESIDUAL_CAT_PATH = 'model_residual_cat.cbm'
MODEL_2ND_CAT_PATH = 'model_2nd_cat.cbm'
MODEL_3RD_CAT_PATH = 'model_3rd_cat.cbm'
MODEL_2ND_ANY_PATH = 'model_2nd_any.txt'
MODEL_ANA_PATH = 'model_ana.txt'
DATA_DIR = 'app_data'
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}
CLUSTER_1_VENUES = [2, 3, 4, 14, 22]  # 戸田02, 江戸川03, 平和島04, 鳴門14, 福岡22

VENUE_MAP = {
    1: '桐生', 2: '戸田', 3: '江戸川', 4: '平和島', 5: '多摩川',
    6: '浜名湖', 7: '蒲郡', 8: '常滑', 9: '津', 10: '三国',
    11: 'びわこ', 12: '住之江', 13: '尼崎', 14: '鳴門', 15: '丸亀',
    16: '児島', 17: '宮島', 18: '徳山', 19: '下関', 20: '若松',
    21: '芦屋', 22: '福岡', 23: '唐津', 24: '大村'
}


# =====================================================================
# 1. スクレイパー & 特徴量エンジニアリング
# =====================================================================

class BoatRaceScraper:
    _session = None

    @classmethod
    def get_session(cls) -> requests.Session:
        if cls._session is None:
            cls._session = requests.Session()
            cls._session.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                "Connection": "keep-alive"
            })
            adapter = requests.adapters.HTTPAdapter(pool_connections=15, pool_maxsize=30, max_retries=3)
            cls._session.mount("https://", adapter)
            cls._session.mount("http://", adapter)
        return cls._session

    @classmethod
    def get_soup(cls, url: str, timeout: int = 20, max_retries: int = 3):
        session = cls.get_session()
        for attempt in range(max_retries):
            try:
                resp = session.get(url, timeout=timeout)
                resp.raise_for_status()
                resp.encoding = resp.apparent_encoding or 'utf-8'
                return BeautifulSoup(resp.text, 'html.parser')
            except Exception as e:
                if attempt == max_retries - 1:
                    st.error(f"データ取得エラー: {e}")
                    return None
                time.sleep(1.0)
        return None


    @staticmethod
    def parse_float(text):
        try:
            return float(re.search(r'([\d\.]+)', text).group(1))
        except Exception:
            return 0.0

    @staticmethod
    def get_odds(date_str, venue_code, race_no):
        jcd = f"{int(venue_code):02d}"
        url = f"https://www.boatrace.jp/owpc/pc/race/odds3t?rno={race_no}&jcd={jcd}&hd={date_str}"
        soup = BoatRaceScraper.get_soup(url)
        odds_data = {}
        if soup:
            try:
                target_tbody = soup.select_one("tbody.is-p3-0")
                if not target_tbody:
                    target_tbody = soup.select_one("div.table1 table tbody")
                if not target_tbody:
                    return {}

                first_places = []
                header_row = target_tbody.parent.select_one("thead tr")
                if header_row:
                    th_tags = header_row.find_all('th', recursive=False)
                    for th in th_tags:
                        if th.has_attr('class') and any('is-boatColor' in c for c in th['class']):
                            th_text = th.get_text(strip=True)
                            num_match = re.match(r'^\s*(\d+)', th_text)
                            if num_match:
                                num = num_match.group(1)
                                if num not in first_places:
                                    first_places.append(num)
                                    if len(first_places) == 6:
                                        break
                
                if len(first_places) != 6:
                    first_places = [str(i) for i in range(1, 7)]

                rows = target_tbody.find_all('tr', recursive=False)
                num_cols = len(first_places)
                current_boat2 = [''] * num_cols
                rowspan_remaining = [0] * num_cols

                for r_idx, row in enumerate(rows):
                    cells = row.find_all('td', recursive=False)
                    cell_ptr = 0
                    for col_idx in range(num_cols):
                        first_boat = first_places[col_idx]
                        boat2 = ""
                        boat3 = ""
                        odds_val = None
                        
                        try:
                            if rowspan_remaining[col_idx] > 0:
                                rowspan_remaining[col_idx] -= 1
                                if cell_ptr + 1 < len(cells):
                                    boat2 = current_boat2[col_idx]
                                    boat3 = cells[cell_ptr].get_text(strip=True)
                                    odds_txt = cells[cell_ptr + 1].get_text(strip=True).replace('倍', '').replace(',', '')
                                    try: odds_val = float(odds_txt)
                                    except Exception: pass
                                    cell_ptr += 2
                                else: continue
                            else:
                                if cell_ptr >= len(cells): break
                                current_cell = cells[cell_ptr]
                                if current_cell.has_attr('rowspan'):
                                    boat2_text = current_cell.get_text(strip=True)
                                    if boat2_text.isdigit():
                                        current_boat2[col_idx] = boat2_text
                                        boat2 = boat2_text
                                        try: rowspan_remaining[col_idx] = max(0, int(current_cell['rowspan']) - 1)
                                        except Exception: rowspan_remaining[col_idx] = 0
                                        if cell_ptr + 2 < len(cells):
                                            boat3 = cells[cell_ptr+1].get_text(strip=True)
                                            odds_txt = cells[cell_ptr+2].get_text(strip=True).replace('倍', '').replace(',', '')
                                            try: odds_val = float(odds_txt)
                                            except Exception: pass
                                            cell_ptr += 3
                                        else:
                                            cell_ptr += 1
                                            continue
                                    else:
                                        cell_ptr += 1
                                        continue
                                else:
                                    cell_ptr += 1
                                    continue
                            
                            if boat2.isdigit() and boat3.isdigit() and first_boat != boat2 and first_boat != boat3 and boat2 != boat3 and odds_val is not None and odds_val > 0:
                                odds_data[f"{first_boat}-{boat2}-{boat3}"] = odds_val
                        except Exception: pass
            except Exception: pass
        return odds_data

    @staticmethod
    def get_race_result(date_str: str, venue_code: int, race_no: int) -> Optional[Dict[str, Any]]:
        """
        公式レース結果ページから3連単の確定着順と払戻金（100円あたり）を取得
        URL: https://www.boatrace.jp/owpc/pc/race/raceresult?rno={race_no}&jcd={jcd}&hd={date_str}
        """
        jcd = f"{int(venue_code):02d}"
        url = f"https://www.boatrace.jp/owpc/pc/race/raceresult?rno={race_no}&jcd={jcd}&hd={date_str}"
        soup = BoatRaceScraper.get_soup(url)
        if not soup:
            return None
            
        try:
            tables = soup.find_all('table')
            for t in tables:
                tbody = t.find('tbody')
                if not tbody:
                    continue
                rows = tbody.find_all('tr')
                for r in rows:
                    text = r.get_text(separator=' ', strip=True)
                    if '3連単' in text:
                        cells = [c.get_text(strip=True) for c in r.find_all(['td', 'th'])]
                        combo = None
                        payout = None
                        for c in cells:
                            m_combo = re.search(r'([1-6])\s*[-=]\s*([1-6])\s*[-=]\s*([1-6])', c)
                            if m_combo:
                                combo = f"{m_combo.group(1)}-{m_combo.group(2)}-{m_combo.group(3)}"
                            if '¥' in c or '￥' in c or '円' in c:
                                try:
                                    payout = int(re.sub(r'[^\d]', '', c))
                                except Exception:
                                    pass
                        if combo and payout is not None:
                            return {
                                'combo': combo,
                                'payout_per_100': payout
                            }
        except Exception as e:
            pass
        return None

    @staticmethod
    def get_race_data(date_str, venue_code, race_no):

        jcd = f"{int(venue_code):02d}"
        url_before = f"https://www.boatrace.jp/owpc/pc/race/beforeinfo?rno={race_no}&jcd={jcd}&hd={date_str}"
        url_list = f"https://www.boatrace.jp/owpc/pc/race/racelist?rno={race_no}&jcd={jcd}&hd={date_str}"
        
        soup_before = BoatRaceScraper.get_soup(url_before)
        soup_list = BoatRaceScraper.get_soup(url_list)
        
        if not soup_before or not soup_list:
            return None
            
        weather = {'wind_direction': 0, 'wind_speed': 0.0, 'wave_height': 0.0}
        try:
            w = soup_before.select_one("div.weather1_body")
            if w:
                ws = w.select_one(".is-wind span.weather1_bodyUnitLabelData")
                if ws: weather['wind_speed'] = BoatRaceScraper.parse_float(ws.text)
                wh = w.select_one(".is-wave span.weather1_bodyUnitLabelData")
                if wh: weather['wave_height'] = BoatRaceScraper.parse_float(wh.text)
                wd = w.select_one(".is-windDirection p")
                if wd:
                    cls = wd.get('class', [])
                    d = next((c for c in cls if c.startswith('is-wind') and c != 'is-windDirection'), None)
                    if d: weather['wind_direction'] = int(re.sub(r'\D', '', d))
        except Exception: pass

        boat_before = {}
        try:
            for i, tb in enumerate(soup_before.select("table.is-w748 tbody")):
                tds = tb.select("td")
                ex_val = None
                if len(tds) >= 5:
                    txt = tds[4].get_text(strip=True)
                    if txt and txt != '\xa0':
                        try: ex_val = float(re.search(r'([\d\.]+)', txt).group(1))
                        except Exception: pass
                if ex_val is not None:
                    if (i+1) not in boat_before: boat_before[i+1] = {}
                    boat_before[i+1]['ex_time'] = ex_val
            
            for idx, row in enumerate(soup_before.select("table.is-w238 tbody tr")):
                bn_span = row.select_one("span.table1_boatImage1Number")
                if bn_span:
                    b = int(bn_span.text.strip())
                    pred_c = idx + 1
                    st_span = row.select_one("span.table1_boatImage1Time")
                    val = 0.20
                    if st_span:
                        txt_raw = st_span.text.strip()
                        if 'L' in txt_raw: val = 1.0
                        elif 'F' in txt_raw:
                            try:
                                sub = txt_raw.replace('F', '')
                                val = -float(sub)
                            except Exception: val = -0.05
                        else:
                            val = BoatRaceScraper.parse_float(txt_raw)
                            
                    if b not in boat_before: boat_before[b] = {}
                    boat_before[b]['st'] = val
                    boat_before[b]['pred_course'] = pred_c
        except Exception: pass

        rows = []
        try:
            for i, tb in enumerate(soup_list.select("tbody.is-fs12")):
                bn = i + 1
                if bn > 6: break
                if bn not in boat_before or 'ex_time' not in boat_before[bn]:
                    continue
                
                racer_id = 9999
                racer_name = ''
                try: 
                    a_tag = tb.select("td")[2].select_one("a")
                    if a_tag:
                        racer_name = a_tag.get_text(strip=True)
                    txt = tb.select("td")[2].select_one("div").get_text()
                    racer_id = int(re.search(r'(\d{4})', txt).group(1))
                except Exception: pass

                branch = 'Unknown'
                weight = 52.0
                racer_rank = 'B1'
                try:
                    td2 = tb.select("td")[2]
                    txt_full = td2.get_text(" ", strip=True)
                    match_w = re.search(r'(\d{2}\.\d)kg', txt_full)
                    if match_w: weight = float(match_w.group(1))
                    prefectures = r"(群馬|埼玉|東京|福井|静岡|愛知|三重|滋賀|大阪|兵庫|徳島|香川|岡山|広島|山口|福岡|佐賀|長崎)"
                    m = re.search(prefectures, txt_full)
                    if m: branch = m.group(1)
                    m_rank = re.search(r'\b(A1|A2|B1|B2)\b', txt_full)
                    if m_rank: racer_rank = m_rank.group(1)
                except Exception: pass

                nat_win_rate = 0.0
                nat_quinella_rate = 0.0
                local_win_rate = 0.0
                try:
                    tds_list = tb.select("td")
                    if len(tds_list) > 4:
                        col4_txt = tds_list[4].get_text(" ", strip=True)
                        nums_nat = re.findall(r'(\d+\.\d+)', col4_txt)
                        if len(nums_nat) >= 1:
                            nat_win_rate = float(nums_nat[0])
                        if len(nums_nat) >= 2:
                            nat_quinella_rate = float(nums_nat[1])
                    if len(tds_list) > 5:
                        col5_txt = tds_list[5].get_text(" ", strip=True)
                        nums_loc = re.findall(r'(\d+\.\d+)', col5_txt)
                        if len(nums_loc) >= 1:
                            local_win_rate = float(nums_loc[0])
                except Exception: pass

                prior_results = ""
                try:
                    rank_row = tb.select_one("tr.is-fBold")
                    if rank_row:
                        res_texts = [td.get_text(strip=True) for td in rank_row.select("td")]
                        cleaned_res = []
                        for t in res_texts:
                            if not t: continue
                            t_norm = t.translate(str.maketrans('０１２３４５６７８９', '0123456789'))
                            if re.match(r'^[1-6FLKS欠失転不]$', t_norm):
                                cleaned_res.append(t_norm)
                        prior_results = " ".join(cleaned_res)
                except Exception: pass

                tds = tb.select("td")
                motor = 30.0
                try:
                    txt = tds[6].get_text(" ", strip=True).replace('%', '')
                    parts = txt.split()
                    if len(parts) >= 2: motor = float(parts[1])
                    else: motor = float(parts[0])
                except Exception: pass
                
                boat = 30.0
                try:
                    if len(tds) > 7:
                        txt = tds[7].get_text(" ", strip=True).replace('%', '')
                        parts = txt.split()
                        if len(parts) >= 2: boat = float(parts[1])
                        else: boat = float(parts[0])
                except Exception: pass
                
                row = {
                    'race_id': f"{date_str}_{venue_code}_{race_no}",
                    'boat_number': bn,
                    'racer_id': racer_id,
                    'racer_name': racer_name,
                    'motor_rate': motor,
                    'boat_rate': boat,
                    'exhibition_time': boat_before[bn]['ex_time'],
                    'exhibition_start_timing': boat_before.get(bn, {}).get('st', 0.20),
                    'pred_course': boat_before.get(bn, {}).get('pred_course', bn),
                    'wind_direction': weather['wind_direction'],
                    'wind_speed': weather['wind_speed'],
                    'wave_height': weather['wave_height'],
                    'prior_results': prior_results,
                    'branch': branch,
                    'racer_rank': racer_rank,
                    'weight': weight,
                    'nat_win_rate': nat_win_rate,
                    'nat_quinella_rate': nat_quinella_rate,
                    'local_win_rate': local_win_rate
                }

                rows.append(row)
        except Exception as e:
            st.error(f"出走表パースエラー: {e}")
            return None
            
        return pd.DataFrame(rows)


def add_advanced_features(df):
    if 'prior_results' in df.columns:
        df['is_F_holder'] = df['prior_results'].astype(str).apply(lambda x: 1 if 'F' in x else 0)
    else:
        df['is_F_holder'] = 0
        
    st_col = 'course_avg_st' if 'course_avg_st' in df.columns else 'exhibition_start_timing'
    if st_col in df.columns:
        df['corrected_st'] = df[st_col] + (df['is_F_holder'] * 0.05)
    else:
        df['corrected_st'] = 0.20
        
    if 'race_id' not in df.columns:
        df['race_id'] = 'single_race'
    sort_col = 'pred_course' if 'pred_course' in df.columns else 'boat_number'
    df = df.sort_values(['race_id', sort_col])

    prev_sts = df.groupby('race_id')['corrected_st'].shift(1)
    df['inner_st_gap_corrected'] = (df['corrected_st'] - prev_sts).fillna(0.0)
    df.loc[df[sort_col] == 1, 'inner_st_gap_corrected'] = 0.0
    
    if 'motor_rate' in df.columns and 'exhibition_time' in df.columns:
        df['motor_rank'] = df.groupby('race_id')['motor_rate'].rank(ascending=False, method='min')
        df['tenji_rank'] = df.groupby('race_id')['exhibition_time'].rank(ascending=True, method='min')
        df['motor_gap'] = df['motor_rank'] - df['tenji_rank']
    else:
        df['motor_gap'] = 0.0
        
    if 'course_quinella_rate' in df.columns and 'nat_quinella_rate' in df.columns:
        df['specialist_score'] = (df['course_quinella_rate'] - df['nat_quinella_rate']).fillna(0.0)
    elif 'course_1st_rate' in df.columns and 'nat_win_rate' in df.columns:
        df['specialist_score'] = df['course_1st_rate'] - df['nat_win_rate']
    elif 'venue_course_1st_rate' in df.columns and 'nat_win_rate' in df.columns:
        df['specialist_score'] = df['venue_course_1st_rate'] - df['nat_win_rate']
    else:
        df['specialist_score'] = 0.0
        
    if 'nige_count' in df.columns and 'course_run_count' in df.columns:
        df['my_nige_rate'] = df['nige_count'] / (df['course_run_count'] + 1.0)
        df['my_sashi_rate'] = df['sashi_count'] / (df['course_run_count'] + 1.0)
        df['my_makuri_rate'] = df['makuri_count'] / (df['course_run_count'] + 1.0)
        
        c1_nige_rate = df.groupby('race_id')['my_nige_rate'].transform('first')
        df['sashi_potential'] = (df['my_sashi_rate'] * (1.0 - c1_nige_rate)).fillna(0.0)
        df.loc[df[sort_col] == 1, 'sashi_potential'] = 0.0
        
        df['st_rank'] = df.groupby('race_id')['corrected_st'].rank(ascending=True)
        inner_st_rank = df.groupby('race_id')['st_rank'].shift(1).fillna(3.5)
        df['makuri_potential'] = (df['my_makuri_rate'] * inner_st_rank).fillna(0.0)
        df.loc[df[sort_col] == 1, 'makuri_potential'] = 0.0
    else:
        df['sashi_potential'] = 0.0
        df['makuri_potential'] = 0.0
    df = df.sort_values(['race_id', 'boat_number'])
        
    bias_path = os.path.join(DATA_DIR, 'venue_frame_bias.csv')
    if os.path.exists(bias_path):
        try:
            bias_df = pd.read_csv(bias_path)
            bias_df['venue_code'] = bias_df['venue_code'].astype(str).str.zfill(2)
            bias_df['boat_number'] = bias_df['boat_number'].astype(int)
            
            venue_map_codes = {
                '桐生': '01', '戸田': '02', '江戸川': '03', '平和島': '04', '多摩川': '05',
                '浜名湖': '06', '蒲郡': '07', '常滑': '08', '津': '09', '三国': '10',
                'びわこ': '11', '住之江': '12', '尼崎': '13', '鳴門': '14', '丸亀': '15',
                '児島': '16', '宮島': '17', '徳山': '18', '下関': '19', '若松': '20',
                '芦屋': '21', '福岡': '22', '唐津': '23', '大村': '24'
            }
            if 'venue_name' in df.columns:
                df['temp_venue_code'] = df['venue_name'].map(venue_map_codes).fillna('00')
                df = df.merge(bias_df, left_on=['temp_venue_code', 'boat_number'], right_on=['venue_code', 'boat_number'], how='left')
                df.drop(columns=['temp_venue_code', 'venue_code'], inplace=True, errors='ignore')
                df['venue_frame_win_rate'] = df.get('venue_frame_win_rate', pd.Series([0.16]*len(df))).fillna(0.16)
        except Exception:
            df['venue_frame_win_rate'] = 0.16
    else:
        df['venue_frame_win_rate'] = 0.16

    # 階級・実力補正特徴量 (train_model.py 準拠)
    rank_map = {'A1': 4, 'A2': 3, 'B1': 2, 'B2': 1}
    if 'racer_rank' in df.columns:
        df['racer_rank_num'] = df['racer_rank'].astype(str).str.strip().map(rank_map).fillna(2).astype(int)
    elif 'racer_rank_num' not in df.columns:
        df['racer_rank_num'] = 2
    df['rank_numeric'] = df['racer_rank_num']
    rank_mean_lookup = {4: 6.6695, 3: 5.7890, 2: 4.5525, 1: 2.6491}
    if 'nat_win_rate' in df.columns:
        df['level_adjusted_win_rate'] = df['nat_win_rate'] * df['rank_numeric']
        expected_rank_mean = df['rank_numeric'].map(rank_mean_lookup).fillna(4.5525)
        df['rank_skill_gap'] = (df['nat_win_rate'] - expected_rank_mean).fillna(0.0)
    else:
        df['level_adjusted_win_rate'] = 0.0
        df['rank_skill_gap'] = 0.0
        
    return df


def add_v4_features(df: pd.DataFrame) -> pd.DataFrame:
    """v4.0 Edge 特徴量生成 (train_model.add_v4_features / auto_trader.add_v4_features と完全同一)"""
    df = df.copy()
    if 'race_id' not in df.columns:
        df['race_id'] = 'single_race'

    mot_series = pd.to_numeric(df.get('motor_rate', 33.0), errors='coerce').fillna(33.0)
    df['motor_rate'] = mot_series
    mot = mot_series.to_numpy(dtype=float)
    is_z = (mot <= 1.0).astype(int)
    is_ext = (
        (mot <= 1.0)
        | np.isclose(mot, 50.0, atol=0.15)
        | np.isclose(mot, 100.0, atol=0.15)
        | np.isclose(mot, 33.3, atol=0.2)
        | np.isclose(mot, 25.0, atol=0.15)
    ).astype(int)
    df['_is_z'] = is_z
    df['_is_ext'] = is_ext
    rz = df.groupby('race_id', sort=False)['_is_z'].transform('sum').to_numpy()
    rext = df.groupby('race_id', sort=False)['_is_ext'].transform('sum').to_numpy()
    rmax = df.groupby('race_id', sort=False)['motor_rate'].transform('max').to_numpy()
    rmin = df.groupby('race_id', sort=False)['motor_rate'].transform('min').to_numpy()

    fresh_flag = ((rz >= 1) | ((rmax - rmin >= 45.0) & (rext >= 3))).astype(float)
    w_rel = np.where(rz >= 2, 0.20, np.where(fresh_flag > 0.5, 0.45, 1.0))
    df['is_fresh_motor_race'] = fresh_flag
    df['adj_motor_rate'] = w_rel * mot + (1.0 - w_rel) * 33.3
    df.drop(columns=['_is_z', '_is_ext'], inplace=True)

    df['adj_motor_rank'] = df.groupby('race_id', sort=False)['adj_motor_rate'].rank(ascending=False, method='min')
    if 'tenji_rank' in df.columns:
        df['adj_motor_gap'] = (df['adj_motor_rank'] - pd.to_numeric(df['tenji_rank'], errors='coerce').fillna(3.5)).fillna(0.0)
    else:
        df['adj_motor_gap'] = 0.0

    c1r = pd.to_numeric(df.get('course_1st_rate', 0.0), errors='coerce').fillna(0.0)
    c2r = pd.to_numeric(df.get('course_quinella_rate', 0.0), errors='coerce').fillna(0.0)
    c3r = pd.to_numeric(df.get('course_trifecta_rate', 0.0), errors='coerce').fillna(0.0)
    df['course_2nd_only_rate'] = np.maximum(0.0, c2r - c1r)
    df['course_3rd_only_rate'] = np.maximum(0.0, c3r - c2r)

    sort_col = 'pred_course' if 'pred_course' in df.columns else 'boat_number'
    df = df.sort_values(['race_id', sort_col]).reset_index(drop=True)

    cst = pd.to_numeric(df.get('corrected_st', 0.18), errors='coerce').fillna(0.18)
    df['corrected_st'] = cst
    mak = pd.to_numeric(df.get('makuri_rate', 0.0), errors='coerce').fillna(0.0)
    df['makuri_rate'] = mak
    outer_st = df.groupby('race_id', sort=False)['corrected_st'].shift(-1).fillna(cst)
    outer_mak = df.groupby('race_id', sort=False)['makuri_rate'].shift(-1).fillna(0.0)

    df['outer_st_gap'] = (outer_st - cst).fillna(0.0)
    df['outer_makuri_pressure'] = (outer_mak * np.maximum(0.0, 0.08 - df['outer_st_gap'])).fillna(0.0)

    df = df.sort_values(['race_id', 'boat_number']).reset_index(drop=True)
    nw = pd.to_numeric(df.get('nat_win_rate', 4.5), errors='coerce').fillna(4.5)
    ext = pd.to_numeric(df.get('exhibition_time', 6.80), errors='coerce').fillna(6.80)
    df['nat_win_rate'] = nw
    df['exhibition_time'] = ext

    sub_mask = df['boat_number'] >= 2
    sub_df = df.loc[sub_mask, ['race_id', 'nat_win_rate', 'adj_motor_rate', 'exhibition_time']]
    g_sub = sub_df.groupby('race_id', sort=False)
    s_nw_mean = g_sub['nat_win_rate'].mean()
    s_nw_std = g_sub['nat_win_rate'].std().replace(0, 0.8).fillna(0.8).clip(lower=0.3)
    s_ex_mean = g_sub['exhibition_time'].mean()
    s_ex_std = g_sub['exhibition_time'].std().replace(0, 0.05).fillna(0.05).clip(lower=0.02)
    s_mo_mean = g_sub['adj_motor_rate'].mean()

    df['sub5_win_z'] = ((nw - df['race_id'].map(s_nw_mean).fillna(4.8)) / df['race_id'].map(s_nw_std).fillna(0.8)).fillna(0.0)
    df['sub5_ex_z'] = ((df['race_id'].map(s_ex_mean).fillna(6.8) - ext) / df['race_id'].map(s_ex_std).fillna(0.05)).fillna(0.0)
    df['sub5_motor_diff'] = (df['adj_motor_rate'] - df['race_id'].map(s_mo_mean).fillna(33.3)).fillna(0.0)

    b1_nw = df.loc[df['boat_number'] == 1].set_index('race_id')['nat_win_rate']
    df['b1_vs_sub5_win_gap'] = (df['race_id'].map(b1_nw).fillna(5.5) - df['race_id'].map(s_nw_mean).fillna(4.8)).fillna(0.0)

    return df


def fetch_series_momentum(venue_code: int, racer_ids: list, race_date: str = None, current_times: dict = None) -> dict:
    """
    対象会場・今節（同一会場で過去7日以内〜当日）における出走選手の過去展示タイム履歴をDBから取得し、
    前走展示タイム差 (ex_momentum_diff) および 節間平均偏差 (ex_momentum_deviation) を算出する。
    リアルタイムスクレイピング時（未確定・DB未保存データ）でも current_times とDB履歴を自動結合して計算。
    """
    momentum_dict = {rid: {'ex_momentum_diff': 0.0, 'ex_momentum_deviation': 0.0} for rid in racer_ids}
    if not racer_ids:
        return momentum_dict

    sqlite_paths = ['boatrace.db', r'D:\BOAT2504_Base_line\BOAT2504_DB\boatrace.db']
    sqlite_db = None
    for sp in sqlite_paths:
        if os.path.exists(sp):
            sqlite_db = sp
            break

    racer_times = {int(rid): [] for rid in racer_ids}
    found_in_sqlite = False

    if sqlite_db:
        try:
            import sqlite3
            conn = sqlite3.connect(sqlite_db)
            cursor = conn.cursor()
            placeholders = ','.join(['?'] * len(racer_ids))
            
            if race_date:
                # 8桁の YYYYMMDD 形式なら SQLite用に YYYY-MM-DD に変換
                if len(str(race_date)) == 8 and str(race_date).isdigit():
                    formatted_date = f"{str(race_date)[:4]}-{str(race_date)[4:6]}-{str(race_date)[6:]}"
                else:
                    formatted_date = str(race_date)
                    
                date_filter = "AND r.race_date >= date(?, '-7 days') AND r.race_date <= ?"
                params = [int(venue_code)] + [int(r) for r in racer_ids] + [formatted_date, formatted_date]
            else:
                date_filter = "AND r.race_date >= date('now', '-7 days')"
                params = [int(venue_code)] + [int(r) for r in racer_ids]

            query = f"""
            SELECT re.racer_id, bi.exhibition_time
            FROM before_info bi
            JOIN races r ON bi.race_id = r.race_id
            JOIN race_entries re ON bi.race_id = re.race_id AND bi.boat_number = re.boat_number
            WHERE CAST(r.venue_code AS INTEGER) = ?
              AND re.racer_id IN ({placeholders})
              {date_filter}
              AND bi.exhibition_time > 0
            ORDER BY r.race_date ASC, r.race_number ASC
            """

            cursor.execute(query, params)
            rows = cursor.fetchall()
            conn.close()
            
            if rows:
                for r_id, ex_time in rows:
                    r_id = int(r_id)
                    if r_id in racer_times:
                        racer_times[r_id].append(float(ex_time))
                found_in_sqlite = True
        except Exception:
            pass

    # SQLiteで見つからないか0件の場合は Supabase (クラウド) にフォールバック
    total_historical_runs = sum(len(v) for v in racer_times.values())
    if not found_in_sqlite or total_historical_runs == 0:
        try:
            cloud_times_map = db_manager.get_cloud_series_momentum(venue_code, racer_ids, race_date=race_date)
            if cloud_times_map:
                for rid, t_list in cloud_times_map.items():
                    if t_list:
                        racer_times[int(rid)] = t_list
        except Exception:
            pass

    for r_id in racer_ids:
        r_id = int(r_id)
        times = racer_times.get(r_id, [])
        cur_ex = float(current_times.get(r_id, 0.0)) if current_times and pd.notna(current_times.get(r_id)) else 0.0
        
        if cur_ex > 0:
            if len(times) == 0:
                momentum_dict[r_id]['ex_momentum_diff'] = 0.0
                momentum_dict[r_id]['ex_momentum_deviation'] = 0.0
            elif len(times) >= 1 and abs(times[-1] - cur_ex) < 1e-4:
                # 過去データとして既にDBに含まれる場合
                if len(times) >= 2:
                    current_ex_val = times[-1]
                    prev_ex_val = times[-2]
                    exp_mean = np.mean(times)
                    momentum_dict[r_id]['ex_momentum_diff'] = float(current_ex_val - prev_ex_val)
                    momentum_dict[r_id]['ex_momentum_deviation'] = float(current_ex_val - exp_mean)
                else:
                    momentum_dict[r_id]['ex_momentum_diff'] = 0.0
                    momentum_dict[r_id]['ex_momentum_deviation'] = 0.0
            else:
                # リアルタイム未保存レース（DBの過去走 + 今回スクレイピングした展示タイムを結合）
                prev_ex_val = times[-1]
                all_times = times + [cur_ex]
                exp_mean = np.mean(all_times)
                momentum_dict[r_id]['ex_momentum_diff'] = float(cur_ex - prev_ex_val)
                momentum_dict[r_id]['ex_momentum_deviation'] = float(cur_ex - exp_mean)
        else:
            # DB内の既存データからのみ算出
            if len(times) >= 2:
                current_ex_val = times[-1]
                prev_ex_val = times[-2]
                exp_mean = np.mean(times)
                momentum_dict[r_id]['ex_momentum_diff'] = float(current_ex_val - prev_ex_val)
                momentum_dict[r_id]['ex_momentum_deviation'] = float(current_ex_val - exp_mean)
            else:
                momentum_dict[r_id]['ex_momentum_diff'] = 0.0
                momentum_dict[r_id]['ex_momentum_deviation'] = 0.0

        
    return momentum_dict




class FeatureEngineer:
    @staticmethod
    def process(df, venue_name, race_date=None):
        df['venue_name'] = venue_name
        try:
            r_course = pd.read_csv(os.path.join(DATA_DIR, 'static_racer_course.csv'))
            r_venue = pd.read_csv(os.path.join(DATA_DIR, 'static_racer_venue.csv'))
            v_course = pd.read_csv(os.path.join(DATA_DIR, 'static_venue_course.csv'))
            r_params = pd.read_csv(os.path.join(DATA_DIR, 'static_racer_params.csv'))
            
            df['racer_id'] = df['racer_id'].astype(int)
            df['pred_course'] = df['pred_course'].astype(int)
            r_course['RacerID'] = r_course['RacerID'].astype(int)
            r_course['Course'] = r_course['Course'].astype(int)
            r_venue['RacerID'] = r_venue['RacerID'].astype(int)
            v_course['course_number'] = v_course['course_number'].astype(int)
            r_params['racer_id'] = r_params['racer_id'].astype(int)

            df = df.merge(r_course, left_on=['racer_id', 'pred_course'], right_on=['RacerID', 'Course'], how='left')
            df.rename(columns={
                'RacesRun': 'course_run_count',
                'QuinellaRate': 'course_quinella_rate',
                'TrifectaRate': 'course_trifecta_rate',
                'FirstPlaceRate': 'course_1st_rate',
                'AvgStartTiming': 'course_avg_st',
                'Nige': 'nige_count', 
                'Makuri': 'makuri_count',
                'Sashi': 'sashi_count',
                'Makurizashi': 'makurizashi_count'
            }, inplace=True)

            venue_map_rev = {v: k for k, v in VENUE_MAP.items()}
            df['venue_code_int'] = df['venue_name'].map(venue_map_rev).fillna(0).astype(int)
            df['venue_code_y'] = df['venue_code_int'].astype(str).str.zfill(2)
            r_venue['Venue'] = pd.to_numeric(r_venue['Venue'], errors='coerce').fillna(0).astype(int)
            
            df = df.merge(r_venue, left_on=['racer_id', 'venue_code_int'], right_on=['RacerID', 'Venue'], how='left')
            
            if 'local_win_rate' in df.columns:
                 df['local_win_rate'] = df['local_win_rate'].replace(0.0, np.nan)
                 if 'WinRate' in df.columns:
                     df['local_win_rate'] = df['local_win_rate'].fillna(df['WinRate'])
            elif 'WinRate' in df.columns:
                 df['local_win_rate'] = df['WinRate']

            v_course_clean = v_course.drop(columns=['venue_code'], errors='ignore')
            df = df.merge(v_course_clean, left_on=['venue_name', 'pred_course'], right_on=['venue_name', 'course_number'], how='left')
            df['venue_code_y'] = df['venue_code_int'].astype(str).str.zfill(2)
            df.rename(columns={'rate_1st': 'venue_course_1st_rate', 'rate_2nd': 'venue_course_2nd_rate', 'rate_3rd': 'venue_course_3rd_rate'}, inplace=True)
            
            # r_params からは st_std_dev (および nat_win_rate 未取得時のフォールバック) のみを結合し、
            # コース別決まり手 (nige_count 等) や nat_win_rate の _x/_y 衝突を防止する
            if 'st_std_dev' in r_params.columns:
                df = df.merge(r_params[['racer_id', 'st_std_dev']].drop_duplicates(subset=['racer_id']), on='racer_id', how='left')
            if 'nat_win_rate' in r_params.columns:
                r_nat_map = dict(zip(r_params['racer_id'], r_params['nat_win_rate']))
                if 'nat_win_rate' not in df.columns:
                    df['nat_win_rate'] = df['racer_id'].map(r_nat_map).fillna(0.0)
                else:
                    df['nat_win_rate'] = df['nat_win_rate'].replace(0.0, np.nan).fillna(df['racer_id'].map(r_nat_map)).fillna(0.0)
        except Exception: pass
        
        required_cols = ['makuri_count', 'nige_count', 'sashi_count', 'makurizashi_count', 'nat_win_rate', 'nat_quinella_rate', 'course_run_count', 'local_win_rate', 'st_std_dev']
        for c in required_cols:
            if c not in df.columns: df[c] = 0.0
            else: df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
            
        def parse_prior(x):
            if isinstance(x, (int, float)) and not np.isnan(x):
                x = str(int(x))
            if not isinstance(x, str): return 3.5
            try:
                ranks = [float(c) for c in x if c in '123456']
                if ranks: return sum(ranks) / len(ranks)
            except Exception: pass
            return 3.5
            
        df['series_avg_rank'] = df['prior_results'].apply(parse_prior)
        denom = df['course_run_count'].replace(0, 1)
        df['makuri_rate'] = df['makuri_count'] / denom
        df['nige_rate'] = df['nige_count'] / denom
        df['sashi_rate'] = df.get('sashi_count', 0.0) / denom
        df['makurizashi_rate'] = df.get('makurizashi_count', 0.0) / denom

        # Advanced Features
        df = add_advanced_features(df)
        df = df.sort_values('pred_course')
        
        # 直前情報未発表時の安全なデフォルト補完
        if 'exhibition_time' not in df.columns or df['exhibition_time'].isna().all() or (df['exhibition_time'] == 0).all():
            df['exhibition_time'] = 6.80
        else:
            df['exhibition_time'] = pd.to_numeric(df['exhibition_time'], errors='coerce').fillna(6.80)
            df['exhibition_time'] = df['exhibition_time'].replace(0.0, 6.80)
            
        # 学習時 (make_data_set.py) と完全一致: inner_st_gap と slit_formation は exhibition_start_timing から算出
        ex_st_s = pd.to_numeric(df['exhibition_start_timing'], errors='coerce').fillna(0.15) if 'exhibition_start_timing' in df.columns else pd.Series(0.15, index=df.index)
        inner_st_s = ex_st_s.shift(1)
        df['inner_st_gap'] = (ex_st_s - inner_st_s).fillna(0.0)
        outer_st_s = ex_st_s.shift(-1)
        avg_neighbor = (inner_st_s.fillna(ex_st_s) + outer_st_s.fillna(ex_st_s)) / 2.0
        df['slit_formation'] = (ex_st_s - avg_neighbor).fillna(0.0)

        c1_nige = df.loc[df['pred_course']==1, 'nige_rate']
        val = c1_nige.values[0] if len(c1_nige) > 0 else 0.5
        df['anti_nige_potential'] = df['makuri_rate'] * (1 - val)
        
        df['wall_strength'] = df['course_quinella_rate'].shift(1).fillna(0)
        df['follow_potential'] = df['makuri_rate'].shift(1).fillna(0) * df['course_quinella_rate']
        
        min_t = df['exhibition_time'].min()
        mean_t = df['exhibition_time'].mean()
        std_t = df['exhibition_time'].std()
        if std_t == 0 or np.isnan(std_t): std_t = 1.0
        df['tenji_z_score'] = (mean_t - df['exhibition_time']) / std_t
        df['linear_rank'] = df['exhibition_time'].rank(method='min', ascending=True)
        df['is_linear_leader'] = (df['linear_rank'] == 1).astype(int)

        # 新規代替モメンタム & レース内展示偏差
        df['ex_diff_from_race_min'] = (df['exhibition_time'] - min_t).fillna(0.0)
        df['ex_diff_from_race_mean'] = (df['exhibition_time'] - mean_t).fillna(0.0)
        df['ex_rank_in_race'] = df['linear_rank']
        
        # 節間展示タイムモメンタム（動的DBクエリ結果をマッピング）
        racer_ids_list = df['racer_id'].dropna().astype(int).tolist()
        v_code_val = int(df['venue_code_int'].iloc[0]) if 'venue_code_int' in df.columns and len(df) > 0 else 1
        current_times = dict(zip(df['racer_id'].astype(int), pd.to_numeric(df['exhibition_time'], errors='coerce'))) if 'exhibition_time' in df.columns else None
        momentum_map = fetch_series_momentum(v_code_val, racer_ids_list, race_date, current_times=current_times)
        
        df['ex_momentum_diff'] = df['racer_id'].map(lambda r: momentum_map.get(int(r), {}).get('ex_momentum_diff', 0.0) if pd.notna(r) else 0.0).fillna(0.0)
        df['ex_momentum_deviation'] = df['racer_id'].map(lambda r: momentum_map.get(int(r), {}).get('ex_momentum_deviation', 0.0) if pd.notna(r) else 0.0).fillna(0.0)

        
        if 'weight_x' in df.columns: df['weight'] = df['weight_x']
        if 'weight' not in df.columns: df['weight'] = 52.0
        df['weight'] = pd.to_numeric(df['weight'], errors='coerce').fillna(52.0)
        df['weight_diff'] = df['weight'] - df['weight'].mean()
        
        df['wind_speed'] = pd.to_numeric(df.get('wind_speed', 0.0), errors='coerce').fillna(0.0)
        df['wave_height'] = pd.to_numeric(df.get('wave_height', 0.0), errors='coerce').fillna(0.0)
        df['high_wind_alert'] = (df['wind_speed'] >= 5).astype(int)

        # 新規環境クロス (風速・波高)
        df['is_strong_wind'] = (df['wind_speed'] >= 4.0).astype(float)
        df['is_gale_wind'] = (df['wind_speed'] >= 6.0).astype(float)
        df['wind_makuri_cross'] = df['wind_speed'] * df['makuri_rate']
        df['strong_wind_makuri'] = df['is_strong_wind'] * df['makuri_rate']
        df['wind_makurizashi_cross'] = df['wind_speed'] * df['makurizashi_rate']
        df['strong_wind_outer_adv'] = df['is_strong_wind'] * (df['pred_course'] >= 3).astype(float)
        df['wind_nige_vulnerability'] = df['wind_speed'] * (1.0 - df['nige_rate']) * (df['pred_course'] == 1).astype(float)

        df['wave_weight_prod'] = df['wave_height'] * df['weight']
        df['wave_weight_ratio'] = df['wave_height'] / np.maximum(df['weight'], 40.0)
        df['is_high_wave'] = (df['wave_height'] >= 4.0).astype(float)
        df['high_wave_heavy_penalty'] = df['is_high_wave'] * np.maximum(0.0, df['weight'] - 52.0)
        df['high_wave_inner_risk'] = df['is_high_wave'] * (df['pred_course'] == 1).astype(float)
        
        df['nat_win_rate'] = pd.to_numeric(df['nat_win_rate'], errors='coerce').fillna(0.0)
        df['local_win_rate'] = pd.to_numeric(df['local_win_rate'], errors='coerce').fillna(0.0)
        df['local_perf_diff'] = df['local_win_rate'] - df['nat_win_rate']

        wind_dir_to_angle = {
            '北': 0.0, '北北東': 22.5, '北東': 45.0, '東北東': 67.5, '東': 90.0, '東南東': 112.5,
            '南東': 135.0, '南南東': 157.5, '南': 180.0, '南南西': 202.5, '南西': 225.0, '西南西': 247.5,
            '西': 270.0, '西北西': 292.5, '北西': 315.0, '北北西': 337.5
        }
        def wind_deg_from_val(x):
            try:
                if isinstance(x, (int, float)) and not np.isnan(x):
                    ix = int(x)
                    return (ix - 1) * 22.5 if 1 <= ix <= 16 else 0.0
                if isinstance(x, str):
                    if x.isdigit():
                        ix = int(x)
                        return (ix - 1) * 22.5 if 1 <= ix <= 16 else 0.0
                    return wind_dir_to_angle.get(x, 0.0)
            except Exception:
                pass
            return 0.0

        df['wind_angle_deg'] = df['wind_direction'].apply(wind_deg_from_val)
        venue_tailwind_from = {
            '桐生': 135, '戸田': 90, '江戸川': 180, '平和島': 180, '多摩川': 270,
            '浜名湖': 180, '蒲郡': 270, '常滑': 270, '津': 135, '三国': 180,
            'びわこ': 225, '住之江': 270, '尼崎': 90, '鳴門': 135, '丸亀': 180,
            '児島': 225, '宮島': 270, '徳山': 135, '下関': 270, '若松': 270,
            '芦屋': 135, '福岡': 0, '唐津': 135, '大村': 315
        }
        df['venue_tailwind_deg'] = df['venue_name'].map(venue_tailwind_from).fillna(0)
        angle_diff_rad = np.radians(df['wind_angle_deg'] - df['venue_tailwind_deg'])
        df['wind_vector_long'] = df['wind_speed'] * np.cos(angle_diff_rad)
        df['wind_vector_lat'] = df['wind_speed'] * np.sin(angle_diff_rad)

        if 'race_date' not in df.columns: df['race_date'] = '20000101'
        
        wind_map_8 = {
            0: '無風', 17: '無風', '0': '無風', '17': '無風',
            1: '北', 2: '北東', 3: '北東', 4: '東', 5: '東', 6: '南東', 7: '南東', 8: '南',
            9: '南', 10: '南西', 11: '南西', 12: '西', 13: '西', 14: '北西', 15: '北西', 16: '北',
            '北北東': '北東', '東北東': '東', '東南東': '南東', '南南東': '南',
            '南南西': '南西', '西南西': '西', '西北西': '北西', '北北西': '北'
        }
        df['wind_direction'] = df['wind_direction'].replace(wind_map_8).astype(str).replace('nan', '無風')

        df = df.loc[:, ~df.columns.duplicated()]
        for col in df.columns:
            if col not in ['race_id', 'race_date', 'venue_name', 'prior_results', 'wind_direction', 'branch', 'class', 'racer_class', 'venue_code_y', 'racer_name', 'racer_rank']:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

        df = add_v4_features(df)
        df = df.sort_values('boat_number').reset_index(drop=True)

        return df



def prepare_features_for_model(df_feat, model):
    feats = model.feature_name()
    pandas_cats = model.pandas_categorical
    df_out = pd.DataFrame(index=df_feat.index)
    
    cat_cols_map = {}
    if pandas_cats:
        cat_candidates = ['branch', 'venue_code_y', 'wind_direction', 'class', 'racer_class']
        actual_cat_cols = [f for f in feats if f in cat_candidates]
        for i, col_name in enumerate(actual_cat_cols):
            if i < len(pandas_cats):
                cat_cols_map[col_name] = pandas_cats[i]
                
    for f in feats:
        if f in cat_cols_map:
            cat_list = cat_cols_map[f]
            if f in df_feat.columns:
                raw_val = df_feat[f]
                if isinstance(raw_val, pd.DataFrame):
                    val_series = raw_val.iloc[:, 0].astype(str)
                else:
                    val_series = raw_val.astype(str)
            elif f == 'venue_code_y' and 'venue_code_int' in df_feat.columns:
                val_series = df_feat['venue_code_int'].astype(str).str.zfill(2)
            elif f == 'venue_code_y' and 'temp_venue_code' in df_feat.columns:
                val_series = df_feat['temp_venue_code'].astype(str).str.zfill(2)
            else:
                val_series = pd.Series([cat_list[0]] * len(df_feat), index=df_feat.index)
            df_out[f] = pd.Categorical(val_series, categories=cat_list)
        else:
            if f in df_feat.columns:
                raw_val = df_feat[f]
                if isinstance(raw_val, pd.DataFrame):
                    raw_val = raw_val.iloc[:, 0]
                df_out[f] = pd.to_numeric(raw_val, errors='coerce').fillna(0.0).astype(float)
            elif f == 'syn_win_rate':
                df_out[f] = 0.0
            else:
                df_out[f] = 0.0
                
    return df_out



def predict_ensemble_residual_margin(df_feat, lgb_path: str, cat_path: Optional[str] = None, cat_weight: float = 0.50) -> np.ndarray:
    if not os.path.exists(lgb_path):
        return np.zeros(len(df_feat), dtype=float)
    model_l = lgb.Booster(model_file=lgb_path)
    df_l = prepare_features_for_model(df_feat, model_l)
    raw_l = np.asarray(model_l.predict(df_l, raw_score=True), dtype=float)
    if (not _HAS_CATBOOST) or (not cat_path) or (not os.path.exists(cat_path)):
        return raw_l
    try:
        model_c = CatBoostClassifier()
        model_c.load_model(cat_path)
        cb_feats = list(model_c.feature_names_)
        cat_idx = set(model_c.get_cat_feature_indices())
        df_cb = pd.DataFrame(index=df_l.index)
        for idx_f, col in enumerate(cb_feats):
            if idx_f in cat_idx:
                df_cb[col] = df_l[col].astype(object).fillna('').astype(str) if col in df_l.columns else df_feat.get(col, '').astype(str)
            else:
                src_s = df_l[col] if col in df_l.columns else df_feat.get(col, 0.0)
                df_cb[col] = pd.to_numeric(src_s, errors='coerce').fillna(0.0).astype(float)
        pool = CatBoostPool(df_cb, cat_features=sorted(list(cat_idx)))
        raw_c = np.asarray(model_c.predict(pool, prediction_type='RawFormulaVal'), dtype=float)
        return (1.0 - cat_weight) * raw_l + cat_weight * raw_c
    except Exception:
        return raw_l



def calculate_dutching_bets(
    benter_probs: Dict[str, float],
    odds_dict: Dict[str, float],
    budget: int = 1000,
    target_cum_prob: float = 0.50,
    max_combos: int = 8,
    min_combos: int = 2,
    min_synthetic_odds: float = 2.5
) -> Dict[str, int]:
    """
    的中特化: 累積確率50%（最大8点）を勝率順に抽出し、
    合成オッズ >= min_synthetic_odds (デフォルト2.5倍) の制約下で
    オッズ逆数比によるダッチング資金配分とトリガミ回避ループを実行
    """
    # 1. 確率降順ソート & 有効オッズフィルタ (Odds > 1.0)
    valid_combos = []
    for combo, prob in sorted(benter_probs.items(), key=lambda x: x[1], reverse=True):
        o = odds_dict.get(combo, 0.0)
        if o > 1.0 and prob > 0:
            valid_combos.append((combo, prob, o))
            
    if not valid_combos:
        return {}
        
    # 2. 合成オッズ制約 (min_synthetic_odds) を考慮しながら勝率上位を抽出
    selected = []
    cum_p = 0.0
    inv_sum = 0.0
    max_inv_sum = (1.0 / min_synthetic_odds) if min_synthetic_odds > 0 else 0.95
    
    for item in valid_combos:
        c_name, c_prob, c_odds = item
        next_inv_sum = inv_sum + (1.0 / c_odds)
        
        # 既に1点以上あり、追加すると合成オッズが min_synthetic_odds を下回る場合は追加をストップ
        if selected and next_inv_sum > max_inv_sum:
            if len(selected) >= min_combos:
                break
            elif len(selected) + 1 >= min_combos and next_inv_sum <= 0.90:
                selected.append(item)
                cum_p += c_prob
                inv_sum = next_inv_sum
                break
            else:
                break
                
        selected.append(item)
        cum_p += c_prob
        inv_sum = next_inv_sum
        
        if (cum_p >= target_cum_prob or len(selected) >= max_combos) and len(selected) >= min_combos:
            break
            
    if len(selected) < min_combos:
        selected = valid_combos[:min(len(valid_combos), min_combos)]
        
    # 3. トリガミ・合成オッズ厳密調整
    while len(selected) > min_combos:
        s_val = sum(1.0 / o for _, _, o in selected)
        if s_val <= max_inv_sum:
            break
        selected.pop()
        
    # 4. 予算配分 (100円丸め、最低100円)
    def allocate(combos_list, target_budget):
        s = sum(1.0 / o for _, _, o in combos_list)
        if s <= 0:
            return {c: 100 for c, _, _ in combos_list}
        res = {}
        for c, _, o in combos_list:
            raw = target_budget * ((1.0 / o) / s)
            amt = max(100, int(round(raw / 100.0)) * 100)
            res[c] = amt
        return res
        
    bets = allocate(selected, budget)
    
    # 5. 最終トリガミ検証 & 微調整ループ
    for _ in range(5):
        tot = sum(bets.values())
        trigami_found = False
        for c, _, o in list(selected):
            payout = bets.get(c, 0) * o
            if payout <= tot:
                trigami_found = True
                # 100円追加でガミりを解消可能か判定
                if (bets[c] + 100) * o > (tot + 100):
                    bets[c] += 100
                elif len(selected) > min_combos:
                    # 解消困難な場合は最下位買い目を削除して再配分
                    selected.pop()
                    bets = allocate(selected, budget)
                    break
        if not trigami_found:
            break
            
    return bets


# =====================================================================
# 2. Sidebar Navigation & Global Controls
# =====================================================================


# DB 初期化 (自動マイグレーション)
try:
    db_manager.init_database()
except Exception:
    pass

st.sidebar.title("🚤 BOATRACE AI Dual Quant")

# 操作モード切替
app_mode = st.sidebar.radio(
    "🧭 操作モード選択",
    [
        "📊 自動運用ダッシュボード (Auto Dashboard)",
        "🛡️ 的中特化パネル (Hit-Focused)",
        "💣 万舟スナイパーパネル (Man-shu Sniper)",
        "🎯 マニュアル推論 (Manual Mode)"
    ],
    index=0
)

st.sidebar.markdown("---")

# DB 接続バッジ
with db_manager.get_db_connection() as db:
    if db.is_postgres:
        st.sidebar.success("🟢 Supabase (PostgreSQL 17) 接続中")
    else:
        st.sidebar.info("📁 SQLite (Local DB) 接続中")
        st.sidebar.caption("💡 Supabaseと同期するには、Streamlit Cloudの [Secrets] に `DATABASE_URL` を設定してください。")

if st.sidebar.button("🧹 キャッシュクリア (Clear Cache)", use_container_width=True):
    st.cache_data.clear()
    st.sidebar.success("キャッシュをクリアしました！")


# =====================================================================
# 3. Mode A: 📊 自動運用ダッシュボード (Auto Dashboard)
# =====================================================================

if app_mode == "📊 自動運用ダッシュボード (Auto Dashboard)":
    st.title("📊 自動運用モニタリングダッシュボード")
    st.caption("`auto_trader.py` による自動推論・Gatekeeper判定・推奨買い目・確定収支のリアルタイム集計")

    # 上部コントロールバー
    col_c1, col_c2, col_c3, col_c4 = st.columns([2, 1, 1.2, 1])
    with col_c1:
        today_date_str = datetime.date.today().strftime('%Y%m%d')
        date_filter_mode = st.selectbox(
            "📅 抽出期間 (Date Filter)",
            [f"本日 ({today_date_str})", "全期間 (All History)"],
            index=0
        )
        selected_date = today_date_str if "本日" in date_filter_mode else None
        
    with col_c2:
        if st.button("🔄 最新データ再取得", use_container_width=True):
            st.rerun()

    with col_c3:
        if st.button("🏁 結果即時更新", help="公式から最新の確定着順・払戻金を取得して的中判定と収支を更新します", use_container_width=True):
            import auto_trader
            try:
                importlib.reload(db_manager)
                importlib.reload(auto_trader)
            except Exception:
                pass
            with st.spinner("公式レース結果を取得・精算中..."):
                try:
                    settled = auto_trader.settle_race_results(selected_date)
                    if settled:
                        st.success(f"🎉 {len(settled)} 件のレース結果を確定・更新しました！")
                    else:
                        st.info("未確定レースはありませんでした（または結果未発表）。")
                except Exception as e:
                    st.error(f"結果精算エラー: {e}")
            st.rerun()

            
    with col_c4:
        if st.button("🧪 モック推論生成", help="テスト用の模擬投資GOレースを生成してDBへ保存します", use_container_width=True):
            import auto_trader
            with st.spinner("模擬レース推論を実行中..."):
                auto_trader.evaluate_mock_race(venue_code=18, race_no=10, dry_run=True)
            st.success("テスト用モックレースを生成しました！")
            st.rerun()

    # KPI メトリクス
    stats = db_manager.get_dashboard_stats(selected_date) or {}
    
    net_profit = stats.get('net_profit', 0)
    resolved_bet = stats.get('resolved_bet', 0)
    total_payout = stats.get('total_payout', 0)
    recovery_rate = stats.get('recovery_rate', 0.0)
    resolved_races = stats.get('resolved_races', 0)
    hit_rate = stats.get('hit_rate', 0.0)
    hit_count = stats.get('hit_count', 0)
    miss_count = stats.get('miss_count', 0)
    total_evaluated = stats.get('total_evaluated', 0)
    gatekeeper_passed = stats.get('gatekeeper_passed', 0)
    gatekeeper_rate = stats.get('gatekeeper_rate', 0.0)
    investment_go = stats.get('investment_go', 0)
    total_recommended_bet = stats.get('total_recommended_bet', 0)
    
    st.markdown("### 📈 確定収支 & 運用パフォーマンス サマリー")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        profit_color = "#00E676" if net_profit > 0 else ("#FF5252" if net_profit < 0 else "#FFFFFF")
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.85em; color: #888;">💰 確定純損益 (実払戻 - 総投資)</div>
            <div style="font-size: 1.8em; font-weight: 700; color: {profit_color};">{net_profit:+,} <span style="font-size:0.5em; font-weight:400;">円</span></div>
            <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">総投資: {resolved_bet:,}円 / 払戻: {total_payout:,}円</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        rec_color = "#00E676" if recovery_rate >= 100.0 else ("#FFD600" if recovery_rate > 0 else "#FFFFFF")
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.85em; color: #888;">🎯 確定回収率 (ROI)</div>
            <div style="font-size: 1.8em; font-weight: 700; color: {rec_color};">{recovery_rate:.1f} <span style="font-size:0.5em; font-weight:400;">%</span></div>
            <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">確定勝負レース数: {resolved_races:,} R</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.85em; color: #888;">🏆 的中率 (Hit Rate)</div>
            <div style="font-size: 1.8em; font-weight: 700; color: #00E5FF;">{hit_rate:.1%}</div>
            <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">的中: {hit_count}勝 / 確定: {hit_count + miss_count}R</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.85em; color: #888;">🚀 投資GOサイン点灯数</div>
            <div style="font-size: 1.8em; font-weight: 700; color: #FFD600;">{investment_go:,} <span style="font-size:0.5em; font-weight:400;">R</span></div>
            <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">分析: {total_evaluated}R (GK通過: {gatekeeper_rate:.1%})</div>
        </div>
        """, unsafe_allow_html=True)


    st.markdown("---")

    # フィルター設定
    f1, f2 = st.columns([1, 1])
    with f1:
        status_filter = st.selectbox(
            "🔍 ステータス絞り込み",
            ["all", "investment_go", "hit", "miss", "gatekeeper_passed", "sniper_skipped", "gatekeeper_skipped", "skipped_cluster1", "no_value_bets"],
            format_func=lambda x: {
                "all": "全ステータス (All)",
                "investment_go": "🚀 投資GOサインのみ (Investment GO)",
                "hit": "🎯 的中レースのみ (Hits)",
                "miss": "❌ 不的中レースのみ (Misses)",
                "gatekeeper_passed": "🛡️ Gatekeeper通過のみ (Passed)",
                "sniper_skipped": "🎯 Sniper条件未達見送り (Sniper Skipped)",
                "gatekeeper_skipped": "☕ Gatekeeper未達見送り (Skipped)",
                "skipped_cluster1": "🛑 難水面システム除外 (Cluster 1)",
                "no_value_bets": "🔍 EV条件未達見送り (No Value)"
            }.get(x, x)
        )
    with f2:
        venue_filter = st.selectbox(
            "🏟️ 開催場絞り込み",
            ["all"] + list(VENUE_MAP.values()),
            format_func=lambda x: "全会場 (All Venues)" if x == "all" else x
        )

    # 投資GOサイン ピックアップセクション
    go_races = db_manager.get_all_predictions_with_bets(
        date_str=selected_date,
        status_filter="investment_go",
        venue_filter=venue_filter,
        limit=20
    )

    st.markdown("### 🚀 【投資GOサイン】勝負レース & 確定結果")
    if go_races:
        for r in go_races:
            rid = r['race_id']
            vname = r['venue_name']
            rno = r['race_no']
            dtime = r.get('deadline_time', '--:--')
            p1 = r.get('max_p1', 0.0)
            top_b = r.get('top_boat', 1)
            gap = r.get('prob_gap', 0.0)
            cname = r.get('cluster_name', '標準水面')
            cid = r.get('cluster_id', 2)
            bets = r.get('bets', [])
            tbet = r.get('total_bet', 0)
            max_ret = r.get('max_return', 0)
            is_res = r.get('is_resolved', False)
            hstatus = r.get('hit_status', '')
            actual_res = r.get('actual_result', '')
            payout_val = r.get('payout', 0)
            profit_val = r.get('profit', 0)
            
            # 的中ステータスバッジ
            if is_res:
                if hstatus == 'hit':
                    res_badge = f'<span style="background:#00E676;color:#000;padding:4px 10px;border-radius:4px;font-weight:bold;">🎯 的中！ 払戻: {payout_val:,}円 (利益: {profit_val:+,}円)</span>'
                elif hstatus == 'miss':
                    res_badge = f'<span style="background:#616161;color:#fff;padding:4px 10px;border-radius:4px;font-weight:bold;">❌ 不的中 (確定着順: {actual_res}) 損失: {profit_val:,}円</span>'
                else:
                    res_badge = f'<span style="background:#333;color:#aaa;padding:4px 10px;border-radius:4px;">確定: {actual_res}</span>'
            else:
                res_badge = '<span style="background:#FF9800;color:#000;padding:4px 10px;border-radius:4px;font-weight:bold;">⏳ 結果待ち (発走後判定)</span>'
            
            st.markdown(f"""
            <div class="investment-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div style="font-size: 1.25em; font-weight: 700;">
                        🚀 {vname} {rno}R <span style="font-size:0.8em; color:#aaa; font-weight:normal;">(締切: {dtime})</span>
                    </div>
                    <div>
                        {res_badge}
                    </div>
                </div>
                <div style="font-size: 0.9em; color: #ccc; margin-bottom: 12px;">
                    🛡️ <b>Gatekeeper P1:</b> {p1:.1%} ({top_b}号艇本命 / 2位差: {gap:+.1%}) &nbsp;|&nbsp; 
                    🏟️ <b>水面クラスタ:</b> {cname} (Cluster {cid}) &nbsp;|&nbsp; 
                    💰 <b>投資総額:</b> {tbet:,} 円 (最高払戻見込: {max_ret:,} 円)
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if bets:
                df_bets = pd.DataFrame(bets)[['combination', 'bet_amount', 'prob', 'odds', 'ev', 'expected_return']]
                df_bets.columns = ['買い目', '推奨金額 (円)', 'Benter確率', '実オッズ', 'EV (期待値)', '払戻見込 (円)']
                df_bets['推奨金額 (円)'] = df_bets['推奨金額 (円)'].apply(lambda x: f"{x:,} 円")
                df_bets['Benter確率'] = df_bets['Benter確率'].apply(lambda x: f"{x:.2%}")
                df_bets['実オッズ'] = df_bets['実オッズ'].apply(lambda x: f"{x:.1f} 倍")
                df_bets['EV (期待値)'] = df_bets['EV (期待値)'].apply(lambda x: f"{x:.2f}")
                df_bets['払戻見込 (円)'] = df_bets['払戻見込 (円)'].apply(lambda x: f"{x:,} 円")
                st.dataframe(df_bets, use_container_width=True, hide_index=True)
            st.markdown("<br>", unsafe_allow_html=True)
    else:
        st.info("💡 現在、投資条件（水面適格 × Gatekeeper通過 × EV >= 1.25）を満たした勝負レースはありません。自動ワーカー (`auto_trader.py`) が発走5分前にリアルタイム監視待機中です。")

    st.markdown("---")

    # 全推論履歴テーブル
    st.markdown("### 📋 全レース推論 & 的中・確定収支履歴一覧")
    all_races = db_manager.get_all_predictions_with_bets(
        date_str=selected_date,
        status_filter=status_filter,
        venue_filter=venue_filter,
        limit=100
    )

    if all_races:
        history_rows = []
        for r in all_races:
            p1_val = f"{r['max_p1']:.1%}" if r.get('max_p1') is not None else "-"
            top_b_val = f"{r['top_boat']}号艇" if r.get('top_boat') is not None else "-"
            gap_val = f"{r['prob_gap']:+.1%}" if r.get('prob_gap') is not None else "-"
            
            status_badge = {
                'investment_go': '🚀 投資GO',
                'mock_investment_go': '🧪 投資GO(Mock)',
                'entertainment_go': '🍿 エンタメGO',
                'hit_focused_go': '🎯 的中特化GO',
                'sniper_skipped': '🎯 Sniper見送り',
                'gatekeeper_skipped': '☕ GK未達',
                'skipped_cluster1': '🛑 難水面除外',
                'no_value_bets': '🔍 EV未達'
            }.get(r['status'], r['status'])
            
            # 的中ステータス表示
            is_res = r.get('is_resolved', False)
            hstatus = r.get('hit_status', '')
            tbet = r.get('total_bet', 0)
            
            if is_res:
                if hstatus == 'hit':
                    hit_label = "🎯 的中"
                elif hstatus == 'miss':
                    hit_label = "❌ 不的中"
                else:
                    hit_label = "☕ 見送り"
            else:
                hit_label = "⏳ 結果待ち" if tbet > 0 else "☕ 見送り"
                
            actual_res = r.get('actual_result') or "-"
            payout_str = f"{r.get('payout', 0):,} 円" if is_res and hstatus == 'hit' else ("0 円" if is_res and hstatus == 'miss' else "-")
            profit_str = f"{r.get('profit', 0):+,} 円" if is_res and tbet > 0 else "-"
            
            history_rows.append({
                'レースID': r['race_id'],
                '日付': r['race_date'],
                '会場': r['venue_name'],
                'R': f"{r['race_no']}R",
                '締切': r.get('deadline_time', '-'),
                '判定': status_badge,
                '的中結果': hit_label,
                '確定着順': actual_res,
                '投資総額': f"{tbet:,} 円" if tbet > 0 else "-",
                '払戻金額': payout_str,
                '確定損益': profit_str,
                '本命艇': top_b_val,
                'Gatekeeper P1': p1_val,
                '2位差': gap_val,
                '評価日時': str(r['created_at'])[:19]
            })
            
        df_history = pd.DataFrame(history_rows)
        st.dataframe(df_history, use_container_width=True, hide_index=True)
    else:
        st.write("該当する推論履歴データは見つかりませんでした。")

    # Discord 通知ログ エキスパンダー
    with st.expander("📨 Discord Webhook 配信ログ履歴 (最新20件)"):
        logs = db_manager.get_notification_logs(limit=20)
        if logs:
            for log_item in logs:
                st.markdown(f"**[{str(log_item['created_at'])[:19]}] {log_item['title']}** (Status: `{log_item['status']}`)")
                if log_item.get('message_payload'):
                    st.json(log_item['message_payload'])
                st.markdown("---")
        else:
            st.write("配信ログはまだありません。")


# =====================================================================
# 4. Mode B: 🛡️ 的中特化パネル (Hit-Focused Panel - Official Grid View)
# =====================================================================

elif app_mode == "🛡️ 的中特化パネル (Hit-Focused)":
    if "selected_hit_race" not in st.session_state:
        st.session_state.selected_hit_race = None

    # 戦略ガイド（友人共有用・運用ルールボード）
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(213, 0, 249, 0.12), rgba(0, 229, 255, 0.08)); border: 1.5px solid #D500F9; border-radius: 14px; padding: 18px 22px; margin-bottom: 20px; box-shadow: 0 4px 20px rgba(213, 0, 249, 0.15);">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px;">
            <div style="font-size: 1.35em; font-weight: 800; color: #FFFFFF;">
                🎯 【戦略】プール型・変則2連コロガシ <span style="font-size:0.8em; color:#00E5FF;">(目標合成オッズ 2.5倍)</span>
            </div>
            <span style="background: #D500F9; color: #fff; padding: 3px 10px; border-radius: 6px; font-size: 0.8em; font-weight: bold;">FRIENDS GUIDE</span>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 10px;">
            <div style="background: rgba(0,0,0,0.35); border-radius: 8px; padding: 12px 14px; border-left: 3.5px solid #00E5FF;">
                <div style="font-size: 0.85em; color: #00E5FF; font-weight: bold;">1️⃣ 1戦目（基本エントリー）</div>
                <div style="font-size: 1.15em; font-weight: bold; color: #fff; margin-top: 4px;">投資 1,000 円</div>
                <div style="font-size: 0.85em; color: #ccc; margin-top: 2px;">🎯 的中で <b style="color:#00E676; font-size:1.05em;">約 2,500 円</b> 払戻</div>
            </div>
            <div style="background: rgba(0,0,0,0.35); border-radius: 8px; padding: 12px 14px; border-left: 3.5px solid #FFD600;">
                <div style="font-size: 0.85em; color: #FFD600; font-weight: bold;">🛡️ 中間メンタルリセット</div>
                <div style="font-size: 1.15em; font-weight: bold; color: #fff; margin-top: 4px;">500 円をプール（残す）</div>
                <div style="font-size: 0.85em; color: #ccc; margin-top: 2px;">手元に利益確保し全損を完全回避！</div>
            </div>
            <div style="background: rgba(0,0,0,0.35); border-radius: 8px; padding: 12px 14px; border-left: 3.5px solid #00E676;">
                <div style="font-size: 0.85em; color: #00E676; font-weight: bold;">2️⃣ 2戦目（利確チャレンジ）</div>
                <div style="font-size: 1.15em; font-weight: bold; color: #fff; margin-top: 4px;">投資 2,000 円</div>
                <div style="font-size: 0.85em; color: #ccc; margin-top: 2px;">🎯 的中で <b style="color:#00E676; font-size:1.05em;">約 5,000 円</b> ➔ 即利確！</div>
            </div>
        </div>
        <div style="background: rgba(255, 82, 82, 0.15); border: 1px dashed #FF5252; border-radius: 6px; padding: 8px 14px; margin-top: 12px; font-size: 0.9em; color: #FF8A80;">
            ⚡ <b>鉄の掟:</b> 途中で外れた場合は絶対に追い上げず、<b>必ず 1,000円（1戦目）スタートに戻すこと！</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 詳細画面が選択されている場合
    if st.session_state.selected_hit_race:
        selected_race_id = st.session_state.selected_hit_race
        detail = db_manager.get_hit_focused_race_detail(selected_race_id)
        
        if not detail:
            st.warning(f"レースデータ ({selected_race_id}) が見つかりませんでした。")
            if st.button("⬅️ 会場一覧に戻る", use_container_width=True):
                st.session_state.selected_hit_race = None
                st.rerun()
        else:
            col_back, col_space = st.columns([1.5, 4])
            with col_back:
                if st.button("⬅️ 会場一覧に戻る", use_container_width=True):
                    st.session_state.selected_hit_race = None
                    st.rerun()

            vname = detail.get('venue_name', '会場')
            rno = detail.get('race_no', 1)
            dtime = detail.get('deadline_time', '--:--')
            cname = detail.get('cluster_name', '標準水面')
            cid = detail.get('cluster_id', 2)
            p1 = detail.get('max_p1', 0.0) or 0.0
            top_b = detail.get('top_boat', 1)
            gap = detail.get('prob_gap', 0.0) or 0.0
            tbet = detail.get('total_bet', 0) or 0
            min_ret = detail.get('min_return', 0) or 0
            max_ret = detail.get('max_return', 0) or 0
            min_prof = detail.get('min_profit', 0) or 0
            bets_list = detail.get('bets', [])

            # 合成オッズの算出
            inv_odds_sum = sum(1.0 / b['odds'] for b in bets_list if b.get('odds', 0) > 0)
            synthetic_odds = (1.0 / inv_odds_sum) if inv_odds_sum > 0 else 0.0

            is_res = bool(detail.get('is_resolved'))
            act_res = detail.get('actual_result')
            act_pay = detail.get('payout', 0) or 0
            act_prof = detail.get('profit', 0) or 0
            h_stat = detail.get('hit_status', '')

            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(0, 229, 255, 0.1), rgba(0, 150, 136, 0.03)); border: 1.5px solid #00E5FF; border-radius: 12px; padding: 16px 20px; margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div style="font-size: 1.5em; font-weight: 700; color: #00E5FF;">
                        🛡️ {vname} {rno}R 的中特化 AI分析詳細
                    </div>
                    <div style="font-size: 1.0em; color: #FFD600; font-weight: bold;">
                        締切: {dtime}
                    </div>
                </div>
                <div style="font-size: 0.9em; color: #B0BEC5; margin-top: 6px;">
                    🏟️ <b>水面クラスタ:</b> {cname} (Cluster {cid}) &nbsp;|&nbsp; 
                    🛡️ <b>Gatekeeper P1:</b> {p1:.1%} ({top_b}号艇本命 / 2位差: {gap:+.1%})
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 結果確定済みの場合は結果バナーを表示
            if is_res:
                if h_stat == 'hit' or act_prof > 0:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, rgba(0, 230, 118, 0.15), rgba(0, 200, 83, 0.05)); border: 2px solid #00E676; border-radius: 10px; padding: 12px 18px; margin-bottom: 16px;">
                        <div style="font-size: 1.25em; font-weight: bold; color: #00E676;">
                            💮 【的中！】 確定3連単: <span style="color:#FFF; background:#00C853; padding:2px 8px; border-radius:4px;">{act_res}</span>
                        </div>
                        <div style="font-size: 1.0em; color: #E0E0E0; margin-top: 6px;">
                            💰 <b>確定払戻金:</b> <b style="color:#FFD600; font-size:1.15em;">{act_pay:,} 円</b> &nbsp;|&nbsp; 
                            💎 <b>確定純利益:</b> <b style="color:#00E676; font-size:1.15em;">{act_prof:+,} 円</b>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, rgba(255, 82, 82, 0.15), rgba(211, 47, 47, 0.05)); border: 2px solid #FF5252; border-radius: 10px; padding: 12px 18px; margin-bottom: 16px;">
                        <div style="font-size: 1.25em; font-weight: bold; color: #FF5252;">
                            💀 【不的中】 確定3連単: <span style="color:#FFF; background:#D32F2F; padding:2px 8px; border-radius:4px;">{act_res or '未確定'}</span>
                        </div>
                        <div style="font-size: 1.0em; color: #E0E0E0; margin-top: 6px;">
                            💰 <b>確定払戻金:</b> 0 円 &nbsp;|&nbsp; 
                            💸 <b>確定損益:</b> <b style="color:#FF5252; font-size:1.15em;">{act_prof:+,} 円</b>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85em; color: #888;">🎯 推奨買い目数</div>
                    <div style="font-size: 1.8em; font-weight: 700; color: #00E5FF;">{len(bets_list)} <span style="font-size:0.5em; font-weight:400;">点</span></div>
                    <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">累積勝率 50% 抽出</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                synth_color = "#00E676" if synthetic_odds >= 2.5 else "#FFD600"
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85em; color: #888;">⚡ 実効合成オッズ</div>
                    <div style="font-size: 1.8em; font-weight: 700; color: {synth_color};">{synthetic_odds:.2f} <span style="font-size:0.5em; font-weight:400;">倍</span></div>
                    <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">目標 2.50 倍以上制約</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85em; color: #888;">📈 見込払戻レンジ</div>
                    <div style="font-size: 1.6em; font-weight: 700; color: #FFD600;">{min_ret:,} 〜 {max_ret:,} <span style="font-size:0.5em; font-weight:400;">円</span></div>
                    <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">どの目が来ても利益均等化</div>
                </div>
                """, unsafe_allow_html=True)
            with m4:
                prof_color = "#00E676" if min_prof > 0 else "#FFFFFF"
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size: 0.85em; color: #888;">💎 最低純利益 (トリガミ回避)</div>
                    <div style="font-size: 1.8em; font-weight: 700; color: {prof_color};">{min_prof:+,} <span style="font-size:0.5em; font-weight:400;">円</span></div>
                    <div style="font-size: 0.8em; color: #aaa; margin-top: 4px;">ガミり完全防止設計</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")

            # コロガシ段階に応じた資金配分切り替え
            st.markdown("### 📋 的中特化 買い目＆資金配分表 (動的ダッチング)")
            
            stage_choice = st.radio(
                "💰 投資ステージを選択（配分シミュレーション）:",
                ["1️⃣ 1戦目: 1,000円 (基本エントリー)", "2️⃣ 2戦目: 2,000円 (変則コロガシ勝負)"],
                index=0,
                horizontal=True
            )
            
            target_sim_budget = 1000 if "1,000円" in stage_choice else 2000
            
            if bets_list:
                combos_data = [(b['combination'], b.get('prob', 0.0), b.get('odds', 0.0)) for b in bets_list]
                s_sum = sum(1.0 / o for _, _, o in combos_data if o > 0)
                
                rows_display = []
                total_sim_bet = 0
                for c, p, o in combos_data:
                    raw_amt = target_sim_budget * ((1.0 / o) / s_sum) if s_sum > 0 else 100
                    amt = max(100, int(round(raw_amt / 100.0)) * 100)
                    total_sim_bet += amt
                    exp_payout = int((amt / 100.0) * o * 100.0)
                    profit = exp_payout - total_sim_bet
                    is_this_hit = (act_res == c) if is_res else False
                    c_label = f"🎯 {c} (的中!)" if is_this_hit else c
                    rows_display.append({
                        '買い目': c_label,
                        '推奨投資額 (円)': f"{amt:,} 円",
                        '勝率 (Benter)': f"{p:.2%}",
                        '実オッズ': f"{o:.1f} 倍" if o > 0 else "-",
                        'EV (期待値)': f"{(p * o):.2f}",
                        '払戻見込 (円)': f"{exp_payout:,} 円",
                        '純利益 (円)': f"{profit:+,} 円",
                        '_amt': amt,
                        '_payout': exp_payout
                    })
                
                for r in rows_display:
                    p = r['_payout'] - total_sim_bet
                    r['純利益 (円)'] = f"{p:+,} 円"
                    del r['_amt']
                    del r['_payout']
                    
                df_bets_show = pd.DataFrame(rows_display)
                st.dataframe(df_bets_show, use_container_width=True, hide_index=True)
                st.caption(f"💡 【{stage_choice[:3]} 合計投資額: {total_sim_bet:,} 円】 どの買い目が的中しても目標合成オッズ {synthetic_odds:.2f}倍の均等払戻金が得られます。")
            else:
                st.info("このレースの買い目データはありません。")

            # 公式出走表・展示タイム取得エキスパンダー
            with st.expander("🚤 出走表・展示タイム (公式直前データ)"):
                with st.spinner(f"{vname} {rno}R の公式出走データを取得中..."):
                    try:
                        date_pure = detail['race_date'].replace("-", "")
                        df_r = BoatRaceScraper.get_race_data(date_pure, detail['venue_code'], detail['race_no'])
                        if df_r is not None and not df_r.empty:
                            cols_pref = ['boat_number', 'racer_name', 'motor_rate', 'boat_rate', 'exhibition_time', 'tilt', 'exhibition_start_timing']
                            cols_exist = [c for c in cols_pref if c in df_r.columns]
                            df_show = df_r[cols_exist].copy()
                            df_show.rename(columns={
                                'boat_number': '艇番',
                                'racer_name': '選手名',
                                'motor_rate': 'モーター2連率(%)',
                                'boat_rate': 'ボート2連率(%)',
                                'exhibition_time': '展示タイム',
                                'tilt': 'チルト',
                                'exhibition_start_timing': 'ST'
                            }, inplace=True)
                            st.dataframe(df_show, use_container_width=True, hide_index=True)
                        else:
                            st.write("出走表データは展示開始前または取得できませんでした。")
                    except Exception as e:
                        st.caption(f"出走表取得例外: {e}")

    # 会場別グリッド一覧画面 (デフォルト)
    else:
        st.title("🛡️ 的中特化 全レースパネル (Official Grid View)")
        st.caption("全レースの累積勝率50%抽出＆動的ダッチング（目標合成オッズ2.5倍）計算結果を公式アプリ風グリッドで一覧表示")

        col_h1, col_h2, col_h3, col_h4 = st.columns([2, 1.2, 1.2, 1])
        with col_h1:
            today_date = datetime.date.today()
            selected_hit_date = st.date_input("📅 開催日 (Date)", today_date, key="hit_panel_date")
        with col_h2:
            if st.button("🔄 最新更新", use_container_width=True):
                st.rerun()
        with col_h3:
            if st.button("🏁 結果精算", help="公式レース結果を取得して的中特化の収支を確定します", use_container_width=True, key="btn_hit_settle"):
                import auto_trader
                date_str_q = selected_hit_date.strftime('%Y%m%d')
                with st.spinner("レース結果を取得して収支を確定中..."):
                    settled = auto_trader.settle_race_results(target_date=date_str_q)
                    if settled:
                        st.success(f"🎉 {len(settled)} 件のレース結果を確定・更新しました！")
                    else:
                        st.info("確定可能な新規レース結果はありませんでした。")
                st.rerun()
        with col_h4:
            if st.button("🧪 モック生成", help="テスト用の模擬的中特化レースを生成してDBへ保存します", use_container_width=True, key="btn_hit_mock"):
                import auto_trader
                with st.spinner("模擬レース推論を実行中..."):
                    auto_trader.evaluate_mock_race(venue_code=18, race_no=10, dry_run=True)
                st.success("テスト用モックレースを生成しました！")
                st.rerun()

        date_str_query = selected_hit_date.strftime('%Y%m%d')
        hit_races = db_manager.get_hit_focused_races(date_str_query)

        if not hit_races:
            st.info(f"💡 {selected_hit_date.strftime('%Y年%m月%d日')} の的中特化データはまだありません。\n\n自動推論エンジン (`auto_trader.py`) が稼働すると、各レースの締切5分前に自動で蓄積されます。")
        else:
            # 本日の確定成績サマリーバー (確定レースがある場合)
            resolved_hit_races = [r for r in hit_races if bool(r.get('is_resolved'))]
            if resolved_hit_races:
                res_cnt = len(resolved_hit_races)
                h_cnt = sum(1 for r in resolved_hit_races if r.get('hit_status') == 'hit')
                tot_inv = sum(r.get('total_bet', 0) or 0 for r in resolved_hit_races)
                tot_pay = sum(r.get('payout', 0) or 0 for r in resolved_hit_races)
                tot_prof = tot_pay - tot_inv
                hit_pct = (h_cnt / res_cnt * 100.0) if res_cnt > 0 else 0.0
                roi_pct = (tot_pay / tot_inv * 100.0) if tot_inv > 0 else 0.0
                prof_c = "#00E676" if tot_prof > 0 else ("#FF5252" if tot_prof < 0 else "#FFFFFF")

                st.markdown(f"""
                <div style="background: rgba(0,0,0,0.4); border: 1.5px solid #455A64; border-radius: 10px; padding: 12px 18px; margin-top: 10px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                    <div>📊 <b>本日確定成績:</b> <span style="color:#00E5FF; font-weight:bold;">{res_cnt}</span> レース確定</div>
                    <div>🎯 <b>的中数:</b> <span style="color:#00E676; font-weight:bold;">{h_cnt}</span> / {res_cnt} (<span style="color:#00E676; font-weight:bold;">{hit_pct:.1f}%</span>)</div>
                    <div>💰 <b>総投資:</b> {tot_inv:,} 円 | <b>総払戻:</b> {tot_pay:,} 円</div>
                    <div>💎 <b>確定収支:</b> <span style="color:{prof_c}; font-size:1.15em; font-weight:bold;">{tot_prof:+,} 円</span> (回収率: <b>{roi_pct:.1f}%</b>)</div>
                </div>
                """, unsafe_allow_html=True)

            # 会場ごとにグループ化
            venues_dict = {}
            for r in hit_races:
                vcode = r['venue_code']
                vname = r['venue_name']
                key = (vcode, vname)
                if key not in venues_dict:
                    venues_dict[key] = []
                venues_dict[key].append(r)

            # 会場順にグリッド描画
            for (vcode, vname), v_races in venues_dict.items():
                cname = v_races[0].get('cluster_name', '標準水面') if v_races else '標準水面'
                cid = v_races[0].get('cluster_id', 2) if v_races else 2
                
                st.markdown(f"""
                <div style="background: rgba(255,255,255,0.03); border-left: 4px solid #00E5FF; padding: 6px 14px; border-radius: 4px; margin-top: 12px; margin-bottom: 8px;">
                    <span style="font-size: 1.2em; font-weight: bold; color: #FFFFFF;">🏟️ {vname}</span>
                    <span style="font-size: 0.85em; color: #888; margin-left: 10px;">(会場コード: {vcode:02d} / {cname})</span>
                    <span style="font-size: 0.85em; color: #00E5FF; float: right;">蓄積: {len(v_races)} / 12 R</span>
                </div>
                """, unsafe_allow_html=True)

                # 4カラムでボタンを配置 (1行4レース、最大3行)
                for row_idx in range(0, len(v_races), 4):
                    chunk = v_races[row_idx:row_idx+4]
                    cols = st.columns(4)
                    for c_idx, r_item in enumerate(chunk):
                        with cols[c_idx]:
                            r_no = r_item['race_no']
                            d_time = r_item.get('deadline_time', '--:--')
                            b_cnt = r_item.get('bets_count', 0)
                            t_bet = r_item.get('total_bet', 0)
                            min_p = r_item.get('min_profit', 0)
                            is_r_resolved = bool(r_item.get('is_resolved'))
                            r_act_combo = r_item.get('actual_result', '')
                            r_payout = r_item.get('payout', 0) or 0
                            r_profit = r_item.get('profit', 0) or 0
                            r_hit_stat = r_item.get('hit_status', '')
                            
                            if is_r_resolved:
                                if r_hit_stat == 'hit' or r_profit > 0:
                                    btn_label = f"🏁 **{r_no}R** ({r_act_combo})\n\n💮 **的中! {r_profit:+,}円**\n\n払戻: {r_payout:,}円"
                                elif r_hit_stat == 'miss' or r_profit <= 0:
                                    btn_label = f"🏁 **{r_no}R** ({r_act_combo})\n\n💀 **ハズレ {r_profit:+,}円**\n\n払戻: 0円"
                                else:
                                    btn_label = f"🏁 **{r_no}R** ({r_act_combo})\n\n☕ 見送り\n\n収支: 0円"
                            else:
                                btn_label = f"🏁 **{r_no}R** (締切 {d_time})\n\n🎯 {b_cnt}点 ({t_bet:,}円)\n\n予想: {min_p:+,}円"

                            if st.button(btn_label, key=f"hit_grid_{r_item['race_id']}", use_container_width=True):
                                st.session_state.selected_hit_race = r_item['race_id']
                                st.rerun()
                                
                st.markdown("<br>", unsafe_allow_html=True)


# =====================================================================
# 4.5 Mode B2: 💣 万舟スナイパーパネル (Man-shu Sniper)
# =====================================================================

elif app_mode == "💣 万舟スナイパーパネル (Man-shu Sniper)":
    st.title("💣 万舟スナイパー 全レースパネル (100〜500倍帯 少額一撃特化)")
    st.caption(
        "イン過信危険水域 (b1_drop >= 5%〜6%) × 外枠穴オーバーレイ (outer_ov >= 4%〜5%) 検知時に、"
        "100〜500倍帯でEV≥1.20の買い目を100円フラット×最大8点 (最大800円) で狙い撃つ高回収モデル "
        "(2026年OOT検証: 🔥Tier 1 万舟的中率10.5% / 回収率443.5%、💣Tier 2 万舟的中率5.9% / 回収率243.2%)"
    )

    col_m1, col_m2, col_m3 = st.columns([2, 1.2, 1.2])
    with col_m1:
        today_date_m = datetime.date.today()
        selected_manshu_date = st.date_input("📅 開催日 (Date)", today_date_m, key="manshu_panel_date")
    with col_m2:
        if st.button("🔄 最新更新", use_container_width=True, key="btn_manshu_refresh"):
            st.rerun()
    with col_m3:
        if st.button("🏁 結果精算", help="公式レース結果を取得して万舟スナイパーの収支を確定します", use_container_width=True, key="btn_manshu_settle"):
            import auto_trader
            date_str_q = selected_manshu_date.strftime('%Y%m%d')
            with st.spinner("レース結果を取得して収支を確定中..."):
                settled = auto_trader.settle_race_results(target_date=date_str_q)
                if settled:
                    st.success(f"🎉 {len(settled)} 件のレース結果を確定・更新しました！")
                else:
                    st.info("確定可能な新規レース結果はありませんでした。")
            st.rerun()

    date_str_manshu = selected_manshu_date.strftime('%Y%m%d')
    manshu_races = db_manager.get_manshu_races(date_str_manshu) if hasattr(db_manager, 'get_manshu_races') else []

    if not manshu_races:
        st.info(f"💡 {selected_manshu_date.strftime('%Y年%m月%d日')} の万舟スナイパーデータはまだありません。\n\n`auto_trader.py` が各レース締切5分前に自動判定・保存し、発動時は Discord アラートも送信します。")
    else:
        go_manshu = [r for r in manshu_races if str(r.get('status', '')).endswith('go')]
        res_manshu = [r for r in go_manshu if bool(r.get('is_resolved'))]
        res_cnt = len(res_manshu)
        h_cnt = sum(1 for r in res_manshu if r.get('hit_status') == 'hit')
        tot_inv = sum(r.get('total_bet', 0) or 0 for r in res_manshu)
        tot_pay = sum(r.get('payout', 0) or 0 for r in res_manshu)
        tot_prof = tot_pay - tot_inv
        hit_pct = (h_cnt / res_cnt * 100.0) if res_cnt > 0 else 0.0
        roi_pct = (tot_pay / tot_inv * 100.0) if tot_inv > 0 else 0.0
        prof_c = "#00E676" if tot_prof > 0 else ("#FF5252" if tot_prof < 0 else "#FFFFFF")

        st.markdown(f"""
        <div style="background: rgba(30,10,20,0.6); border: 1.5px solid #FF4081; border-radius: 10px; padding: 12px 18px; margin-top: 10px; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div>💣 <b>本日発動レース:</b> <span style="color:#FF80AB; font-weight:bold;">{len(go_manshu)}</span> R (確定: {res_cnt} R)</div>
            <div>🎯 <b>万舟的中数:</b> <span style="color:#00E676; font-weight:bold;">{h_cnt}</span> / {res_cnt} (<span style="color:#00E676; font-weight:bold;">{hit_pct:.1f}%</span>)</div>
            <div>💰 <b>総投資:</b> {tot_inv:,} 円 | <b>総払戻:</b> {tot_pay:,} 円</div>
            <div>💎 <b>確定収支:</b> <span style="color:{prof_c}; font-size:1.15em; font-weight:bold;">{tot_prof:+,} 円</span> (回収率: <b>{roi_pct:.1f}%</b>)</div>
        </div>
        """, unsafe_allow_html=True)

        for r in go_manshu:
            detail = db_manager.get_manshu_race_detail(r['race_id']) if hasattr(db_manager, 'get_manshu_race_detail') else None
            bets = detail.get('bets', []) if detail else []
            tier_str = "🔥 激熱万舟 (Tier 1: 回収443.5%検証)" if r.get('is_gogo_lamp') else "💣 万舟好機 (Tier 2: 回収243.2%検証)"
            b1_d = float(r.get('b1_drop') or 0.0) * 100.0
            out_ov = float(r.get('outer_ov') or 0.0) * 100.0
            with st.expander(f"{tier_str} ｜ {r['venue_name']} {r['race_no']}R (締切 {r.get('deadline_time', '--:--')}) ｜ 1号艇過信: +{b1_d:.1f}% / 外枠穴({r.get('top_boat', 4)}号艇): +{out_ov:.1f}% ｜ {r.get('bets_count', 0)}点 ({r.get('total_bet', 0):,}円)", expanded=True):
                if r.get('is_resolved'):
                    st.markdown(f"**確定着順:** `{r.get('actual_result')}` ｜ **払戻:** `{r.get('payout', 0):,}円` ｜ **確定損益:** `{r.get('profit', 0):+,}円`")
                if bets:
                    df_mb = pd.DataFrame(bets)
                    st.dataframe(df_mb[['combination', 'bet_amount', 'odds', 'prob', 'ev', 'expected_return']], use_container_width=True, hide_index=True)


# =====================================================================
# 5. Mode C: 🎯 マニュアル推論 (Manual Mode)
# =====================================================================

else:
    st.title("🎯 マニュアル推論 & ポートフォリオ最適化")
    st.caption("任意のレースを指定し、目的に合わせた3つのプリセットモードで即時分析")

    today = datetime.date.today()
    
    # サイドバー: プレイモード選択
    st.sidebar.header("🎯 プレイモード選択 (Preset)")
    play_mode = st.sidebar.radio(
        "投資スタイルを選択",
        [
            "🏆 ガチ投資（黄金ベースライン）",
            "🍿 エンタメ（多参戦・微バリュー）",
            "🎯 的中特化（動的ダッチング・トリガミ回避）"
        ],
        index=0,
        help=(
            "・🏆 ガチ投資: 厳格なGatekeeper足切り(P1>=74.38%)、難水面スキップ、EV>=1.25で長期期待値を最大化。\n"
            "・🍿 エンタメ: 全水面参戦、Gatekeeper制限解除、EV>=1.05で高回転勝負。\n"
            "・🎯 的中特化: 累積確率50%（最大8点）を抽出し、どの買い目が的中しても利益が出るようオッズ逆数比で資金配分（ダッチング＆トリガミ自動回避）。"
        )
    )

    # プリセットモードごとの基本パラメーター設定
    if play_mode == "🏆 ガチ投資（黄金ベースライン）":
        mode_key = "honmei_quant"
        mode_badge_html = '<span class="badge-win" style="background-color:#00E676; color:#000; font-size:1.0em; padding:5px 12px; font-weight:700;">🏆 ガチ投資モード（黄金ベースライン v5.0 Edge）</span>'
        default_gk_th = 0.7438
        skip_cluster1 = True
        default_min_ev = 1.20
        default_max_odds = 30.0
        status_success_name = "investment_go"

    elif play_mode == "🍿 エンタメ（多参戦・微バリュー）":
        mode_key = "entertainment"
        mode_badge_html = '<span class="badge-win" style="background-color:#FF9100; color:#fff; font-size:1.0em; padding:5px 12px; font-weight:700;">🍿 エンタメモード（多参戦・微バリュー）</span>'
        default_gk_th = 0.0000
        skip_cluster1 = False
        default_min_ev = 1.05
        default_max_odds = 100.0
        status_success_name = "entertainment_go"

    else:  # "🎯 的中特化（動的ダッチング・トリガミ回避）"
        mode_key = "hit_focused"
        mode_badge_html = '<span class="badge-win" style="background-color:#D500F9; color:#fff; font-size:1.0em; padding:5px 12px; font-weight:700;">🎯 的中特化モード（動的ダッチング・トリガミ回避）</span>'
        default_gk_th = 0.0000
        skip_cluster1 = False
        default_min_ev = 0.00
        default_max_odds = 999.0
        status_success_name = "hit_focused_go"

    # サイドバー: 対象レース指定
    st.sidebar.markdown("---")
    st.sidebar.header("🎯 対象レース指定")
    target_date = st.sidebar.date_input("開催日 (Date)", today)
    venue_code = st.sidebar.selectbox("開催場 (Venue)", list(VENUE_MAP.keys()), format_func=lambda x: f"{x:02d}: {VENUE_MAP[x]}")
    venue_name = VENUE_MAP[venue_code]
    race_no = st.sidebar.selectbox("レース番号 (Race No)", range(1, 13))

    debug_mode = st.sidebar.checkbox("デバッグ情報を表示", value=False)

    # サイドバー: 水面クラスタ情報
    st.sidebar.markdown("---")
    st.sidebar.header("🏟️ 水面クラスタ & Benter設定")
    cluster_d2, cluster_d3, cluster_id, cluster_name = get_cluster_benter_params(venue_code)

    if venue_code in CLUSTER_1_VENUES:
        if skip_cluster1:
            st.sidebar.warning(
                f"⚠️ **水面区分:** {cluster_name} (Cluster {cluster_id})\n\n"
                f"🚨 **難水面除外システム作動中**\n\n"
                f"この会場（戸田・江戸川・平和島・鳴門・福岡）は波乱リスクが高いため、ガチ投資モードでは推論・投資がスキップされます。"
            )
        else:
            st.sidebar.info(
                f"⚠️ **水面区分:** {cluster_name} (Cluster {cluster_id})\n\n"
                f"ℹ️ 難水面ですが、現在のモード（{play_mode}）では全水面参戦のため推論を実行します。"
            )
    else:
        st.sidebar.info(
            f"**水面区分:** {cluster_name} (Cluster {cluster_id})\n\n"
            f"**最適パラメーター:** `d2 = {cluster_d2:.2f}`, `d3 = {cluster_d3:.2f}`"
        )

    use_cluster_auto = st.sidebar.checkbox("会場クラスタ別 最適Benter値を自動適用", value=True)
    if use_cluster_auto:
        d2_effective = cluster_d2
        d3_effective = cluster_d3
        st.sidebar.caption(f"⚡ 自動適用中: d2={d2_effective:.2f}, d3={d3_effective:.2f}")
    else:
        d2_effective = st.sidebar.slider("2着 減衰パラメーター (d2)", min_value=0.05, max_value=1.50, value=float(cluster_d2), step=0.05)
        d3_effective = st.sidebar.slider("3着 減衰パラメーター (d3)", min_value=0.05, max_value=1.50, value=float(cluster_d3), step=0.05)

    # モードに応じたパラメーター入力セクション
    st.sidebar.markdown("---")
    if mode_key == "hit_focused":
        st.sidebar.header("🎯 的中特化（ダッチング配分）設定")
        hit_budget = st.sidebar.slider(
            "1レースあたりの予算 (円)",
            min_value=300,
            max_value=10000,
            value=1000,
            step=100,
            help="指定した予算内で、どの買い目が的中してもトリガミ（ガミり）にならないようにオッズ連動で資金を自動配分します。"
        )
        gatekeeper_th = 0.0
        bankroll = float(hit_budget)
        risk_aversion = 1.0
        min_ev = 0.0
        max_odds = 999.0
        strategy_choice = f"動的ダッチング (予算 {hit_budget:,}円)"
    else:
        st.sidebar.header("🛡️ Gatekeeper & 資金配分設定")
        
        # ガチ投資モードとエンタメモードでの Gatekeeper 閾値
        if mode_key == "honmei_quant":
            gatekeeper_th = st.sidebar.slider(
                "信頼度判定カットオフ (P1 閾値)",
                min_value=0.40,
                max_value=0.90,
                value=float(default_gk_th),
                step=0.005,
                format="%.4f",
                help="Gatekeeper（model_honmei.txt）の1着確率P1がこの値以上のレースのみを勝負レースとして抽出します（黄金ベースライン: 74.38%）。"
            )
        else:  # entertainment
            gatekeeper_th = st.sidebar.slider(
                "信頼度判定カットオフ (P1 閾値)",
                min_value=0.00,
                max_value=0.90,
                value=0.00,
                step=0.05,
                format="%.2f",
                help="エンタメモード: 0.00（足切りなし）で全レース参戦可能。"
            )

        strategy_choice = st.sidebar.radio(
            "資金配分モデル",
            ["固定ウェイト上限 (1点1% / 1R最大2%)", "クォーター・ケリー (Fractional Kelly f=0.25)"],
            index=0
        )

        bankroll = st.sidebar.number_input("想定バンクロール (円)", min_value=10000, max_value=10000000, value=100000, step=10000)
        risk_aversion = st.sidebar.slider("リスク回避度 (λ)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
        min_ev = st.sidebar.number_input("最小期待値閾値 (Min EV)", min_value=0.50, max_value=3.00, value=float(default_min_ev), step=0.05)
        max_odds = st.sidebar.number_input("最大オッズ上限 (Max Odds)", min_value=5.0, max_value=500.0, value=float(default_max_odds), step=5.0)

    # 推論実行ボタン
    if st.button("🚀 レース分析 & 最適買い目算出 (Analyze Race)", type="primary", use_container_width=True):
        st.session_state['run_analysis'] = True

    if st.session_state.get('run_analysis', False):
        date_str = target_date.strftime("%Y%m%d")
        race_id = f"{date_str}_{venue_code}_{race_no}"
        
        # モードバッジ表示
        st.markdown(f"<div style='margin-bottom:12px;'>{mode_badge_html}</div>", unsafe_allow_html=True)
        
        # 難水面（Cluster 1）除外チェック (ガチ投資モードのみ)
        if skip_cluster1 and (venue_code in CLUSTER_1_VENUES):
            st.error(f"🛑 【参戦見送り】{venue_name} は難水面（Cluster 1: 波乱場）に該当するため、ガチ投資モードのシステム保護により推論・投資を即時スキップしました。")
            st.info("💡 黄金ベースラインのバックテスト検証に基づき、イン勝率が安定した標準水面（Cluster 2）およびイン超強水面（Cluster 0）に投資資金を集中させます。\n\n※ 全会場で参戦したい場合は「🍿 エンタメモード」または「🎯 的中特化モード」をご利用ください。")
            
            try:
                db_manager.save_race_prediction(
                    race_id=race_id, race_date=date_str, venue_code=venue_code,
                    venue_name=venue_name, race_no=race_no, deadline_time="マニュアル",
                    top_boat=None, max_p1=None, prob_gap=None, gatekeeper_passed=False,
                    cluster_id=cluster_id, cluster_name=cluster_name, status="skipped_cluster1",
                    source="manual", table_name="manual_race_predictions"
                )
            except Exception: pass
            st.stop()
            
        with st.spinner(f"{venue_name} {race_no}R の直前オッズ・出走表・展示タイムを取得中..."):
            df_race = BoatRaceScraper.get_race_data(date_str, venue_code, race_no)
            all_odds = BoatRaceScraper.get_odds(date_str, venue_code, race_no)
            
        if df_race is None or df_race.empty:
            st.warning("出走表または展示データの取得に失敗しました。展示開始前、発売中止、または非開催日の可能性があります。")
            st.stop()
            
        if not all_odds:
            st.warning("オッズデータの取得に失敗しました。オッズ発表前か、レースが終了している可能性があります。")
            st.stop()
            
        # オッズを Supabase に保存
        try:
            db_manager.save_odds_batch(race_id, all_odds)
        except Exception: pass

        # 特徴量生成 & 欠場艇判定
        df_feat = FeatureEngineer.process(df_race, venue_name, race_date=date_str)
        active_boats = df_feat['boat_number'].tolist()
        absent_boats = sorted(list(set(range(1, 7)) - set(active_boats)))
        
        if absent_boats:
            absent_str = "、".join([f"{b}号艇" for b in absent_boats])
            st.warning(f"📢 **【欠場情報】** {absent_str} は欠場（出走除外）のため、{len(active_boats)}艇立てとして動的推論を実施します。")
            
        # 環境・気象ステータスカード
        st.subheader("🌤️ レース環境・水面ステータス")
        w_spd = float(df_feat['wind_speed'].iloc[0]) if 'wind_speed' in df_feat.columns and len(df_feat) > 0 else 0.0
        w_dir = str(df_feat['wind_direction'].iloc[0]) if 'wind_direction' in df_feat.columns and len(df_feat) > 0 else ''
        wav_h = float(df_feat['wave_height'].iloc[0]) if 'wave_height' in df_feat.columns and len(df_feat) > 0 else 0.0
        
        env_c1, env_c2 = st.columns(2)
        with env_c1:
            if w_spd >= 6.0:
                st.error(f"🌪️ **強烈な風速 ({w_spd:.1f}m / {w_dir})**: 波乱度MAX・まくり差し/外枠警戒（強風クロス発動）")
            elif w_spd >= 4.0:
                st.warning(f"💨 **強風アラート ({w_spd:.1f}m / {w_dir})**: 外枠優位・イン艇旋回リスク上昇（風速クロス発動）")
            else:
                st.info(f"🍃 **安定水面 (風速 {w_spd:.1f}m / {w_dir})**: 気象影響は軽微（標準展開）")
                
        with env_c2:
            if wav_h >= 4.0:
                st.warning(f"🌊 **うねり・高波警戒 (波高 {wav_h:.0f}cm)**: 重い選手へのターン影響・1マーク流れ注意（波高クロス発動）")
            else:
                st.success(f"⚓ **静水面 (波高 {wav_h:.0f}cm)**: 水面コンディション良好")
                
        # 出走各艇のモメンタム & 展示気配サマリー
        with st.expander("⚡ 出走艇の展示気配 & 節間モメンタム分析", expanded=False):
            racer_summary = []
            for _, r_row in df_feat.sort_values('boat_number').iterrows():
                b_no = int(r_row['boat_number'])
                r_name = str(r_row.get('racer_name', f'選手{b_no}'))
                t_val = float(r_row.get('exhibition_time', 6.80))
                m_diff = float(r_row.get('ex_momentum_diff', 0.0))
                is_leader = int(r_row.get('is_linear_leader', 0)) == 1
                
                badges = []
                if is_leader:
                    badges.append("👑 最速展示")
                if m_diff <= -0.03:
                    badges.append(f"🚀 気配急上昇 ({m_diff:+.2f}s)")
                elif m_diff >= 0.03:
                    badges.append(f"⚠️ 気配低下 ({m_diff:+.2f}s)")
                    
                if float(r_row.get('wind_makurizashi_cross', 0.0)) >= 0.5:
                    badges.append("🎯 まくり差し警戒")
                if float(r_row.get('high_wave_heavy_penalty', 0.0)) > 0:
                    badges.append("⚓ 高波重量ペナルティ")
                    
                badge_str = " | ".join(badges) if badges else "特記事項なし"
                racer_summary.append({
                    '艇番': f"{b_no}号艇",
                    '選手名': r_name,
                    '展示タイム': f"{t_val:.2f} 秒",
                    '節間タイム変化': f"{m_diff:+.2f} 秒" if m_diff != 0 else "初走/変化なし",
                    '機力・環境バッジ': badge_str
                })
            st.dataframe(pd.DataFrame(racer_summary), use_container_width=True, hide_index=True)

        # オッズ合成勝率

        syn_dict = {b: 0.0 for b in active_boats}
        for combo, o_val in all_odds.items():
            try:
                parts = combo.split('-')
                b1 = int(parts[0])
                if o_val > 0 and b1 in syn_dict:
                    syn_dict[b1] += (1.0 / o_val)
            except Exception: pass
            
        total_syn = sum(syn_dict.values())
        if total_syn > 0:
            p_norm_syn_dict = {b: syn_dict[b] / total_syn for b in active_boats}
        else:
            p_norm_syn_dict = {b: 1.0 / len(active_boats) for b in active_boats}
            
        # model_honmei は学習データと同様に未正規化の逆数和 (Σ(1/odds)) を syn_win_rate として参照
        df_feat['syn_win_rate'] = df_feat['boat_number'].map(syn_dict).fillna(0.0)
        # model_residual のベースライン init_score には正規化後の市場勝率を使用
        p_norm_syn_series = df_feat['boat_number'].map(p_norm_syn_dict).fillna(1.0 / len(active_boats))
        df_feat['init_score'] = probs_to_init_scores(p_norm_syn_series.to_numpy())

        # Gatekeeper 推論
        model_h = lgb.Booster(model_file=MODEL_HONMEI_PATH)
        df_h = prepare_features_for_model(df_feat, model_h)
        df_feat['score_honmei'] = model_h.predict(df_h)
        calibrator = get_default_calibrator('platt')
        scores_h_dict = dict(zip(df_feat['boat_number'], df_feat['score_honmei']))
        p1_dict_honmei = calibrator.calibrate_scores(scores_h_dict)
        
        sorted_p1 = sorted(p1_dict_honmei.items(), key=lambda x: x[1], reverse=True)
        top_boat, max_p1 = sorted_p1[0]
        prob_gap = (max_p1 - sorted_p1[1][1]) if len(sorted_p1) > 1 else 0.0
        
        # 1. Gatekeeper 判定表示
        st.subheader("🛡️ 第1段階: Gatekeeper スクリーニング判定")
        col_g1, col_g2, col_g3 = st.columns([1, 1, 1])
        with col_g1:
            st.metric("本命艇 (Top Boat)", f"{top_boat} 号艇")
        with col_g2:
            st.metric("Gatekeeper 1着確率 (P1)", f"{max_p1:.2%}", delta=f"閾値差: {max_p1 - gatekeeper_th:+.2%}" if gatekeeper_th > 0 else None)
        with col_g3:
            st.metric("2位との勝率差 (Prob Gap)", f"{prob_gap:+.2%}")
            
        if max_p1 < gatekeeper_th and gatekeeper_th > 0.0:
            st.warning(f"☕ **【参戦見送り】** Gatekeeperの信頼度スコア ({max_p1:.2%}) が基準値 ({gatekeeper_th:.2%}) に満たないため、このレースは投資対象外（No Bet）です。")
            try:
                db_manager.save_race_prediction(
                    race_id=race_id, race_date=date_str, venue_code=venue_code,
                    venue_name=venue_name, race_no=race_no, deadline_time="マニュアル",
                    top_boat=top_boat, max_p1=max_p1, prob_gap=prob_gap, gatekeeper_passed=False,
                    cluster_id=cluster_id, cluster_name=cluster_name, status="gatekeeper_skipped",
                    source="manual", table_name="manual_race_predictions"
                )
            except Exception: pass
            st.stop()
            
        if gatekeeper_th > 0.0:
            st.success(f"🎯 **【Gatekeeper 通過】** 信頼度スコア {max_p1:.2%} ≧ {gatekeeper_th:.2%}！")
        else:
            st.info(f"⚡ **【Gatekeeper 制限解除】** 信頼度スコア {max_p1:.2%}。{play_mode} に従い推論を実行します。")
            
        # Extractor 推論 (v5.0 Edge: LGB 50% + CatBoost 50% 残差アンサンブル & 条件付き2・3着モデル)
        raw_res = predict_ensemble_residual_margin(df_feat, MODEL_RESIDUAL_PATH, MODEL_RESIDUAL_CAT_PATH)
        total_logits = raw_res + df_feat['init_score'].to_numpy()
        p_raw_res = 1.0 / (1.0 + np.exp(-np.clip(total_logits, -30, 30)))
        p_norm_res = p_raw_res / np.sum(p_raw_res)
        p1_dict_residual = dict(zip(df_feat['boat_number'], p_norm_res))

        b1_feat = df_feat[df_feat['boat_number'] == 1]
        b1_motor_rate = float(b1_feat['adj_motor_rate'].iloc[0]) if (len(b1_feat) > 0 and 'adj_motor_rate' in b1_feat.columns and pd.notna(b1_feat['adj_motor_rate'].iloc[0])) else (
            float(b1_feat['motor_rate'].iloc[0]) if (len(b1_feat) > 0 and 'motor_rate' in b1_feat.columns and pd.notna(b1_feat['motor_rate'].iloc[0])) else 0.0
        )
        is_fresh_motor = bool(float(df_feat['is_fresh_motor_race'].iloc[0]) > 0.5) if ('is_fresh_motor_race' in df_feat.columns and len(df_feat) > 0) else False
        wave_height = float(df_feat['wave_height'].iloc[0]) if ('wave_height' in df_feat.columns and pd.notna(df_feat['wave_height'].iloc[0])) else 0.0
        b1_p_res = float(p1_dict_residual.get(1, 0.0))
        b1_p_mkt = float(p_norm_syn_dict.get(1, 0.0))
        is_cluster1_venue = (venue_code in CLUSTER_1_VENUES)

        # 1.5 v4.0 Edge Gatekeeper & Sniper Filter (新モーター初期節ノイズ保護 & 3連単セル条件付きRegime A/B)
        is_regime_a = (not is_cluster1_venue) and (not is_fresh_motor) and (top_boat == 1 and max_p1 >= 0.80 and b1_p_res > b1_p_mkt)
        is_regime_b = (not is_cluster1_venue) and (not is_fresh_motor) and (top_boat == 1 and b1_p_res >= 0.74 and b1_motor_rate >= 35.0)
        regime_c_heads = ()
        is_regime_c = False

        sniper_go = False
        sniper_node = ""
        hybrid_alpha = 0.0
        if is_regime_a:
            sniper_go = True
            sniper_node = "Regime A: 1号艇・市場過小評価オーバーレイ (v4.0 Cell-3rd α=0.80)"
            hybrid_alpha = 0.80
        elif is_regime_b:
            sniper_go = True
            sniper_node = "Regime B: 1号艇・高信頼残差×好モーター (v4.0 Cell-3rd α=0.70)"
            hybrid_alpha = 0.70

        if gatekeeper_th > 0.0:
            if is_fresh_motor:
                st.warning(f"🔧 **【新モーター初期節ノイズ保護スキップ】** モーター2連率に0%/50%極端値が検知されたため投資を保護スキップしました (平滑化Motor={b1_motor_rate:.1f}%)")
                st.stop()
            elif not sniper_go:
                st.warning(f"🎯 **【Sniper Filter 見送り】** 条件未達のため投資スキップ (P1={max_p1:.2%}, ResP1={b1_p_res:.1%}, MktP1={b1_p_mkt:.1%}, Motor={b1_motor_rate:.1f}%)")
                try:
                    db_manager.save_race_prediction(
                        race_id=race_id, race_date=date_str, venue_code=venue_code,
                        venue_name=venue_name, race_no=race_no, deadline_time="マニュアル",
                        top_boat=top_boat, max_p1=max_p1, prob_gap=prob_gap, gatekeeper_passed=True,
                        cluster_id=cluster_id, cluster_name=cluster_name, status="sniper_skipped",
                        source="manual", table_name="manual_race_predictions"
                    )
                except Exception: pass
                st.stop()
            else:
                st.success(f"🎯 **【Sniper Filter 通過】** [{sniper_node}] (P1={max_p1:.2%}, ResP1={b1_p_res:.1%}, MktP1={b1_p_mkt:.1%}, Motor={b1_motor_rate:.1f}%)")

        # Benter 展開 & v4.0 3連単セル条件付き残差ハイブリッド統合
        benter_probs, _, _ = calculate_benter_probs(
            p1_dict_residual,
            d2=d2_effective,
            d3=d3_effective,
            calibration_method='direct'
        )
        benter_probs_dict = {p['combo']: p['prob'] for p in benter_probs}

        p2_manual_map: Dict[int, float] = {}
        mkt2_manual_map: Dict[int, float] = {}
        if hybrid_alpha > 0.0 and os.path.exists(MODEL_2ND_PATH) and os.path.exists(MODEL_3RD_PATH):
            try:
                boats_arr = [int(b) for b in df_feat['boat_number'].to_numpy(dtype=int)]
                syn_arr = df_feat['syn_win_rate'].to_numpy(dtype=float)
                syn_by_b = {boats_arr[i]: float(syn_arr[i]) for i in range(len(boats_arr))}
                mkt2_by_b = {b: 0.0 for b in boats_arr}
                for ck, ov in all_odds.items():
                    if ov and ov > 0 and ck.startswith('1-'):
                        ps = ck.split('-')
                        if len(ps) == 3 and int(ps[1]) in mkt2_by_b:
                            mkt2_by_b[int(ps[1])] += 1.0 / float(ov)
                raw_r2 = predict_ensemble_residual_margin(df_feat, MODEL_2ND_PATH, MODEL_2ND_CAT_PATH)
                raw_r3 = predict_ensemble_residual_margin(df_feat, MODEL_3RD_PATH, MODEL_3RD_CAT_PATH)
                r2_d = {boats_arr[i]: float(raw_r2[i]) for i in range(len(boats_arr))}
                raw_r3_d = {boats_arr[i]: float(raw_r3[i]) for i in range(len(boats_arr))}
                s2_mkt = sum(mkt2_by_b[b] for b in boats_arr if b != 1)
                s2_syn = sum(syn_by_b[b] for b in boats_arr if b != 1)
                cond2_d = {}
                for b2_i in boats_arr:
                    if b2_i == 1:
                        continue
                    mkt2_manual_map[b2_i] = (mkt2_by_b[b2_i] / max(s2_mkt, 1e-9)) if s2_mkt > 0 else 0.20
                    pb2 = np.clip(mkt2_by_b[b2_i] / max(s2_mkt, 1e-9), 1e-4, 1.0 - 1e-4) if s2_mkt > 0 else (
                        np.clip(syn_by_b[b2_i] / max(s2_syn, 1e-9), 1e-4, 1.0 - 1e-4) if s2_syn > 0 else 0.20
                    )
                    cond2_d[b2_i] = max(float(1.0 / (1.0 + np.exp(-np.clip(np.log(pb2 / (1.0 - pb2)) + r2_d[b2_i], -30, 30)))), 1e-9)
                s_c2_b1 = sum(cond2_d.values())
                for b2_i, v2 in cond2_d.items():
                    prob2_c = v2 / max(s_c2_b1, 1e-9)
                    p2_manual_map[b2_i] = prob2_c
                    rem4 = [b for b in boats_arr if b != 1 and b != b2_i]
                    cell_inv = {b3_i: (1.0 / float(all_odds[f"1-{b2_i}-{b3_i}"]) if all_odds.get(f"1-{b2_i}-{b3_i}", 0) > 0 else 0.0) for b3_i in rem4}
                    s_cell = sum(cell_inv.values())
                    sub_sum4 = sum(syn_by_b[b] for b in rem4)
                    c3_post = {}
                    for b3_i in rem4:
                        p_base3 = np.clip(cell_inv[b3_i] / max(s_cell, 1e-9), 1e-4, 1.0 - 1e-4) if s_cell > 0 else (
                            np.clip(syn_by_b[b3_i] / max(sub_sum4, 1e-9), 1e-4, 1.0 - 1e-4) if sub_sum4 > 0 else 0.25
                        )
                        z3 = np.log(p_base3 / (1.0 - p_base3)) + raw_r3_d[b3_i]
                        c3_post[b3_i] = max(float(1.0 / (1.0 + np.exp(-np.clip(z3, -30, 30)))), 1e-9)
                    s_c3 = sum(c3_post.values())
                    for b3_i in rem4:
                        c_key = f"1-{b2_i}-{b3_i}"
                        p_cond = float(p1_dict_residual.get(1, 0.0)) * prob2_c * (c3_post[b3_i] / max(s_c3, 1e-9))
                        benter_probs_dict[c_key] = (1.0 - hybrid_alpha) * benter_probs_dict.get(c_key, 0.0) + hybrid_alpha * p_cond
            except Exception:
                pass

        # 買い目選出 & 資金配分 (v5.0 Edge: ガチ投資は期待値クラスター配分、的中特化は3-4点EVゼロトリガミ優先)
        if mode_key == "hit_focused":
            gogo_m = calculate_ev_filtered_gogo_dutching(
                probabilities=benter_probs_dict,
                odds=all_odds,
                budget=int(hit_budget),
                min_ticket_ev=1.05,
                min_bundle_ev=1.10,
                min_return_mult=1.15
            )
            bets = gogo_m if gogo_m else calculate_dutching_bets(
                benter_probs=benter_probs_dict,
                odds_dict=all_odds,
                budget=int(hit_budget),
                target_cum_prob=0.45,
                max_combos=5,
                min_combos=2
            )
        elif mode_key == "honmei_quant" and ("ケリー" not in strategy_choice):
            c3_rows = df_feat[df_feat['pred_course'] == 3]
            c3_mak = float(c3_rows['makuri_rate'].iloc[0]) if (len(c3_rows) > 0 and 'makuri_rate' in c3_rows.columns) else 0.0
            b4_rows = df_feat[df_feat['boat_number'] == 4]
            b4_sub5_z = float(b4_rows['sub5_win_z'].iloc[0]) if (len(b4_rows) > 0 and 'sub5_win_z' in b4_rows.columns) else 0.0
            allow_14 = (c3_mak >= 0.12) and (p2_manual_map.get(4, 0.0) - mkt2_manual_map.get(4, 0.0) >= 0.015) and (b4_sub5_z >= 0.2)
            target_probs_dict = {
                c: (p if (c.startswith(('1-2-', '1-3-')) or (allow_14 and c in ('1-4-2', '1-4-3', '1-4-5'))) else 0.0)
                for c, p in benter_probs_dict.items()
            }
            golden_budget = max(1000, int(round(float(bankroll) * 0.01 / 100.0)) * 100)
            bets = calculate_value_cluster_dutching_bets(
                probabilities=target_probs_dict,
                odds=all_odds,
                budget=golden_budget,
                min_ticket_ev=1.10,
                min_bundle_ev=1.18,
                min_return_mult=1.15,
                max_odds=float(max_odds),
                max_tickets=3,
                single_super_ev=max(1.25, float(min_ev))
            )
        else:
            optimizer = PortfolioOptimizer()
            kelly_param = 0.25 if "ケリー" in strategy_choice else None
            if mode_key == "honmei_quant":
                target_probs_dict = {
                    c: (p if len(c.split('-')) == 3 and c.split('-')[0] == '1' and c.split('-')[1] in ('2', '3') else 0.0)
                    for c, p in benter_probs_dict.items()
                }
            else:
                target_probs_dict = benter_probs_dict
            
            bets = optimizer.optimize_funds(
                probabilities=target_probs_dict,
                odds=all_odds,
                bankroll=float(bankroll),
                risk_aversion=float(risk_aversion),
                max_exposure=0.02 if mode_key == "honmei_quant" else 0.05,
                max_concentration=0.01 if mode_key == "honmei_quant" else 0.02,
                min_ev=float(min_ev),
                max_odds=float(max_odds),
                kelly_fraction=kelly_param
            )
        
        # 結果表示
        st.markdown("---")
        st.subheader("🚀 第2段階: 推奨買い目 & 資金配分 結果")
        
        if bets:
            total_bet = sum(bets.values())
            returns = [amt * all_odds.get(c, 0.0) for c, amt in bets.items()]
            max_ret = max(returns) if returns else 0.0
            min_ret = min(returns) if returns else 0.0
            
            r1, r2, r3 = st.columns(3)
            with r1: st.metric("推奨選出 買い目数", f"{len(bets)} 点")
            with r2: st.metric("推奨投資総額", f"{total_bet:,} 円", delta=f"設定予算: {int(bankroll):,}円" if mode_key == "hit_focused" else f"資金比率: {total_bet/bankroll:.1%}")
            with r3:
                if mode_key == "hit_focused":
                    st.metric("見込払戻レンジ", f"{int(min_ret):,} 〜 {int(max_ret):,} 円", delta=f"最低純利益: {int(min_ret - total_bet):+,}円")
                else:
                    st.metric("最高払戻見込額", f"{int(max_ret):,} 円")
            
            res_rows = []
            for combo, amt in sorted(bets.items(), key=lambda x: (x[1], benter_probs_dict.get(x[0], 0.0)), reverse=True):
                p = benter_probs_dict.get(combo, 0.0)
                o = all_odds.get(combo, 0.0)
                ev = p * o
                est_ret = int(amt * o)
                net_profit = est_ret - total_bet
                res_rows.append({
                    '買い目': combo,
                    '推奨投資額 (円)': f"{amt:,} 円",
                    'Benter確率': f"{p:.2%}",
                    '実オッズ': f"{o:.1f} 倍" if o > 0 else "-",
                    'EV (期待値)': f"{ev:.2f}",
                    '払戻見込 (円)': f"{est_ret:,} 円" if o > 0 else "-",
                    '純利益 (円)': f"{net_profit:+,} 円" if o > 0 else "-"
                })
            st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)
            
            # Supabase への保存
            try:
                db_manager.save_race_prediction(
                    race_id=race_id, race_date=date_str, venue_code=venue_code,
                    venue_name=venue_name, race_no=race_no, deadline_time="マニュアル",
                    top_boat=top_boat, max_p1=max_p1, prob_gap=prob_gap, gatekeeper_passed=True,
                    cluster_id=cluster_id, cluster_name=cluster_name, status=status_success_name,
                    source="manual", table_name="manual_race_predictions"
                )
                db_manager.save_recommended_bets(race_id, bets, benter_probs_dict, all_odds, table_name="manual_recommended_bets")
                st.caption(f"💾 推論結果および推奨買い目を Supabase データベース（マニュアル専用テーブル）に自動保存しました (Status: `{status_success_name}`, Source: `manual`)。")
            except Exception as e:
                st.caption(f"⚠️ DB保存例外: {e}")
        else:
            st.info(f"🔍 Gatekeeper は通過しましたが、設定条件（EV ≧ {min_ev:.2f}, Odds ≦ {max_odds:.1f}）を満たす期待値プラスの買い目が存在しないため、投資見送り（No Bet）となります。")
            try:
                db_manager.save_race_prediction(
                    race_id=race_id, race_date=date_str, venue_code=venue_code,
                    venue_name=venue_name, race_no=race_no, deadline_time="マニュアル",
                    top_boat=top_boat, max_p1=max_p1, prob_gap=prob_gap, gatekeeper_passed=True,
                    cluster_id=cluster_id, cluster_name=cluster_name, status="no_value_bets",
                    source="manual", table_name="manual_race_predictions"
                )
            except Exception: pass


