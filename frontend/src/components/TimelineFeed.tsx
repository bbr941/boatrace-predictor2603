import React, { useState, useEffect, useMemo } from 'react';
import { HitFocusedPrediction, RacePrediction, BetItem, PredictionMode, isGogoLampActive, isChanceLampActive } from '../types';
import { getBatchRaceBets } from '../services/api';
import { CombinationDisplay } from './CombinationDisplay';
import { Clock, Flame, CheckCircle, AlertCircle, Sparkles, Filter, ArrowUpDown, ChevronRight, Loader2, Star, CheckSquare, PlusCircle } from 'lucide-react';

interface TimelineFeedProps {
  races: (HitFocusedPrediction | RacePrediction)[];
  mode: PredictionMode;
  onSelectRace: (race: HitFocusedPrediction | RacePrediction) => void;
  checkedRaceIds?: string[];
  onToggleCheckedRace?: (raceId: string) => void;
}

type SortType = 'latest' | 'upcoming';
type FilterType = 'all' | 'gogo' | 'chance' | 'invested' | 'unresolved' | 'hit';

export const TimelineFeed: React.FC<TimelineFeedProps> = ({
  races,
  mode,
  onSelectRace,
  checkedRaceIds = [],
  onToggleCheckedRace,
}) => {
  const [betsMap, setBetsMap] = useState<Record<string, BetItem[]>>({});
  const [isLoadingBets, setIsLoadingBets] = useState<boolean>(true);
  const [sortType, setSortType] = useState<SortType>('latest');
  const [filterType, setFilterType] = useState<FilterType>(mode === 'daily_sprint' ? 'invested' : 'all');

  useEffect(() => {
    setFilterType(mode === 'daily_sprint' ? 'invested' : 'all');
  }, [mode]);

  // Load all bets in batch for instant inline display without clicking
  useEffect(() => {
    let active = true;
    const raceIds = races.map((r) => r.race_id);

    if (raceIds.length === 0) {
      setBetsMap({});
      setIsLoadingBets(false);
      return;
    }

    setIsLoadingBets(true);
    getBatchRaceBets(raceIds, mode)
      .then((data) => {
        if (active) {
          setBetsMap(data);
          setIsLoadingBets(false);
        }
      })
      .catch((err) => {
        console.error('Error fetching batch bets:', err);
        if (active) setIsLoadingBets(false);
      });

    return () => {
      active = false;
    };
  }, [races, mode]);

  // Helper for sorting key
  const getSortScore = (r: HitFocusedPrediction | RacePrediction, type: SortType): number => {
    if (type === 'latest') {
      // 1. If created_at is available, use it (newest timestamp first)
      if (r.created_at) {
        return new Date(r.created_at).getTime();
      }
      // 2. Fallback to deadline_time (latest time first)
      if (r.deadline_time) {
        const cleaned = r.deadline_time.replace(/[^0-9:]/g, '');
        const [h, m] = cleaned.split(':').map(Number);
        if (!isNaN(h) && !isNaN(m)) {
          return h * 60 + m;
        }
      }
      return 0;
    } else {
      // 'upcoming': Closest upcoming deadline first
      // Put unresolved upcoming first, then past
      let timeVal = 9999;
      if (r.deadline_time) {
        const cleaned = r.deadline_time.replace(/[^0-9:]/g, '');
        const [h, m] = cleaned.split(':').map(Number);
        if (!isNaN(h) && !isNaN(m)) {
          timeVal = h * 60 + m;
        }
      }
      return (r.is_resolved ? 100000 : 0) + timeVal;
    }
  };

  // Helper: check Tier 1 / Tier 2 across all 3 modes (prioritizing DB flags, with betsMap fallback for legacy rows)
  const checkTier1 = (r: HitFocusedPrediction | RacePrediction): boolean => {
    if (r.is_gogo_lamp !== undefined && r.is_gogo_lamp !== null) {
      return Boolean(r.is_gogo_lamp);
    }
    if (isGogoLampActive(r)) return true;
    if (mode === 'golden_baseline' && (r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss')) {
      const b = betsMap[r.race_id];
      if (b && (b.some((x) => (x.ev || 0) >= 1.38) || b.length >= 2)) return true;
      if (r.bets_count && r.bets_count >= 2) return true;
    }
    return false;
  };

  const checkTier2 = (r: HitFocusedPrediction | RacePrediction): boolean => {
    if (checkTier1(r)) return false;
    if (r.is_chance_lamp !== undefined && r.is_chance_lamp !== null) {
      return Boolean(r.is_chance_lamp);
    }
    if (isChanceLampActive(r)) return true;
    if (mode === 'golden_baseline' && (r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss')) {
      const b = betsMap[r.race_id];
      if (b && (b.length >= 2 || (b.length === 1 && b[0].odds <= 15.0))) return true;
    }
    return false;
  };

  // Filter & Sort
  const processedRaces = useMemo(() => {
    let list = [...races];

    // Filter
    if (filterType === 'gogo') {
      list = list.filter((r) => checkTier1(r));
    } else if (filterType === 'chance') {
      list = list.filter((r) => checkTier1(r) || checkTier2(r));
    } else if (filterType === 'invested') {
      list = list.filter((r) => r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss');
    } else if (filterType === 'unresolved') {
      list = list.filter((r) => !r.is_resolved);
    } else if (filterType === 'hit') {
      list = list.filter((r) => r.hit_status === 'hit');
    }

    // Sort
    list.sort((a, b) => {
      if (sortType === 'latest') {
        return getSortScore(b, 'latest') - getSortScore(a, 'latest');
      } else {
        return getSortScore(a, 'upcoming') - getSortScore(b, 'upcoming');
      }
    });

    return list;
  }, [races, sortType, filterType, betsMap, mode]);

  // 20分スロットごとの最優先レース判定 (1日スプリントモード用: 同時刻重複時の資金分散防止)
  const slotPriorityMap = useMemo<Record<string, 'top' | 'sub' | 'solo'>>(() => {
    if (mode !== 'daily_sprint') return {};
    const groups: Record<number, { id: string; score: number }[]> = {};
    for (const r of races) {
      if (!(r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss')) continue;
      let mins = 720 + (r.race_no || 6) * 25;
      if (r.deadline_time) {
        const cleaned = r.deadline_time.replace(/[^0-9:]/g, '');
        const [h, m] = cleaned.split(':').map(Number);
        if (!isNaN(h) && !isNaN(m)) mins = h * 60 + m;
      }
      const slot = Math.floor(mins / 20);
      const hp = (r as HitFocusedPrediction).target_cum_prob || 0.2;
      const eroi = (r as HitFocusedPrediction).expected_roi || 1.1;
      const score = hp * (eroi - 1.0);
      if (!groups[slot]) groups[slot] = [];
      groups[slot].push({ id: r.race_id, score });
    }
    const out: Record<string, 'top' | 'sub' | 'solo'> = {};
    Object.values(groups).forEach((arr) => {
      if (arr.length === 1) {
        out[arr[0].id] = 'solo';
      } else if (arr.length > 1) {
        arr.sort((a, b) => b.score - a.score);
        out[arr[0].id] = 'top';
        for (let i = 1; i < arr.length; i++) out[arr[i].id] = 'sub';
      }
    });
    return out;
  }, [races, mode]);

  return (
    <div className="space-y-4">
      {/* Control Toolbar */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3 sm:p-4 flex flex-col md:flex-row md:items-center md:justify-between gap-3 shadow-md">
        {/* Sort selector */}
        <div className="flex items-center space-x-2">
          <div className="flex items-center space-x-1 text-xs text-slate-400 font-semibold mr-1">
            <ArrowUpDown className="w-3.5 h-3.5 text-blue-400" />
            <span>並び順:</span>
          </div>
          <div className="flex bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs font-medium">
            <button
              onClick={() => setSortType('latest')}
              className={`px-2.5 py-1 rounded-md transition ${
                sortType === 'latest'
                  ? 'bg-blue-600 text-white font-bold shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              ⚡ 最新公開・配信順 (最新が上)
            </button>
            <button
              onClick={() => setSortType('upcoming')}
              className={`px-2.5 py-1 rounded-md transition ${
                sortType === 'upcoming'
                  ? 'bg-blue-600 text-white font-bold shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              ⏰ 締切が近い順
            </button>
          </div>
        </div>

        {/* Filter chips */}
        <div className="flex items-center flex-wrap gap-1.5 text-xs">
          <div className="flex items-center space-x-1 text-xs text-slate-400 font-semibold mr-1">
            <Filter className="w-3.5 h-3.5 text-slate-500" />
            <span>絞り込み:</span>
          </div>
          {[
            { id: 'all', label: 'すべて' },
            ...(mode === 'manshu_sniper'
              ? [
                  { id: 'gogo', label: '🔥 激熱万舟 (回収443%)', activeClass: 'bg-rose-600 text-white font-bold shadow-sm' },
                  { id: 'chance', label: '💣 万舟好機以上 (回収243%)', activeClass: 'bg-amber-500 text-slate-950 font-black shadow-sm' },
                ]
              : mode === 'daily_sprint'
              ? [
                  { id: 'gogo', label: '⚡ Engine A (イン妙味スジ)', activeClass: 'bg-cyan-600 text-white font-bold shadow-sm' },
                  { id: 'chance', label: '⚔️ Engine A+B (全スプリントGO)', activeClass: 'bg-emerald-500 text-slate-950 font-black shadow-sm' },
                ]
              : mode === 'golden_baseline'
              ? [
                  { id: 'gogo', label: '👑 Tier 1 (超高EV・回収164%)', activeClass: 'bg-pink-600 text-white font-bold shadow-sm' },
                  { id: 'chance', label: '⭐ Tier 2以上 (実弾推奨ライン)', activeClass: 'bg-amber-500 text-slate-950 font-black shadow-sm' },
                ]
              : [
                  { id: 'gogo', label: '🎰 GOGO! (回収110%)', activeClass: 'bg-pink-600 text-white font-bold shadow-sm' },
                  { id: 'chance', label: '⭐ CHANCE以上 (回収100%超)', activeClass: 'bg-amber-500 text-slate-950 font-black shadow-sm' },
                ]),
            { id: 'invested', label: mode === 'daily_sprint' ? '⚡ スプリントGOのみ' : '🎯 参戦レース' },
            { id: 'unresolved', label: '⏳ 未確定' },
            { id: 'hit', label: '💮 的中のみ' },
          ].map((item) => (
            <button
              key={item.id}
              onClick={() => setFilterType(item.id as FilterType)}
              className={`px-2.5 py-1 rounded-lg transition font-medium ${
                filterType === item.id
                  ? (item.activeClass || 'bg-slate-700 text-white font-bold')
                  : 'bg-slate-950 text-slate-400 hover:text-slate-200 border border-slate-800/80 hover:bg-slate-900'
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      {/* Race Count Summary */}
      <div className="flex items-center justify-between text-xs text-slate-400 px-1">
        <span>
          表示中: <strong className="text-white font-mono">{processedRaces.length}</strong> レース
        </span>
        <span className="text-slate-500 text-[11px]">
          ※ 各カード内にすべての買い目・オッズ・配分額を常時表示中
        </span>
      </div>

      {/* Empty State */}
      {processedRaces.length === 0 && (
        <div className="bg-slate-900/40 border border-slate-800 rounded-xl py-16 text-center text-slate-400 space-y-2 px-4">
          <p className="text-sm font-semibold text-slate-300">
            {mode === 'daily_sprint'
              ? '現在この日の『⚡ 1日スプリント』対象レースはまだありません'
              : '該当するレースがありません'}
          </p>
          <p className="text-xs text-slate-500">
            {mode === 'daily_sprint'
              ? '各レース締切5分前の自動評価にて、Engine A（イン妙味スジ）または Engine B（割安裏表）条件を満たした300円勝負レースがリアルタイム配信されます。'
              : '絞り込み条件を変更するか、日付をご確認ください。'}
          </p>
        </div>
      )}

      {/* Timeline Cards Feed */}
      <div className="space-y-3.5">
        {processedRaces.map((race) => {
          const isGogo = checkTier1(race);
          const isChance = checkTier2(race);
          const isResolved = race.is_resolved;
          const hitStatus = race.hit_status;
          const isHit = hitStatus === 'hit';
          const isMiss = hitStatus === 'miss';
          const bets = betsMap[race.race_id] || [];
          const totalBet = race.total_bet || (bets.length > 0 ? bets.reduce((s, b) => s + b.bet_amount, 0) : 1000);
          const profit = race.profit || 0;
          const p1 = race.max_p1 ? (race.max_p1 * 100).toFixed(1) : null;
          const motor = (race as HitFocusedPrediction).motor_rate;
          const expRoi = (race as HitFocusedPrediction).expected_roi;
          const synOdds = (race as HitFocusedPrediction).synthetic_odds ||
            (totalBet > 0 && (race as HitFocusedPrediction).min_return 
              ? (race as HitFocusedPrediction).min_return / totalBet 
              : 0);

          // Card Border / Glow
          let cardBorder = "border-slate-800/90 hover:border-slate-700 bg-slate-900/70";
          if (isResolved) {
            if (isHit) {
              cardBorder = profit < 0
                ? "border-amber-500/50 bg-gradient-to-br from-amber-950/30 via-slate-900/90 to-slate-950 shadow-md shadow-amber-950/20"
                : "border-emerald-500/60 bg-gradient-to-br from-emerald-950/40 via-slate-900/90 to-slate-950 shadow-lg shadow-emerald-950/20";
            } else if (isMiss) {
              cardBorder = "border-slate-800/80 bg-slate-950/90";
            }
          } else if (isGogo) {
            cardBorder = "border-pink-500/70 bg-gradient-to-br from-purple-950/30 via-slate-900/90 to-pink-950/20 shadow-xl shadow-pink-950/35 ring-1 ring-pink-500/50";
          } else if (isChance) {
            cardBorder = "border-amber-400/70 bg-gradient-to-br from-amber-950/30 via-slate-900/90 to-yellow-950/20 shadow-lg shadow-amber-950/30 ring-1 ring-amber-400/50";
          } else if (race.status.includes('go')) {
            cardBorder = "border-blue-500/50 bg-gradient-to-br from-blue-950/30 via-slate-900/90 to-slate-950";
          }

          return (
            <div
              key={race.race_id}
              className={`rounded-xl border transition-all duration-200 overflow-hidden ${cardBorder}`}
            >
              {/* Card Header Bar */}
              <div className="p-3 sm:p-4 bg-slate-950/60 border-b border-white/5 flex flex-wrap items-center justify-between gap-2.5">
                {/* Left: Venue, Race No, Deadline */}
                <div className="flex items-center flex-wrap gap-2">
                  <div className="flex items-center space-x-1.5">
                    <span className="px-2.5 py-1 rounded-lg text-xs font-bold bg-blue-600 text-white shadow-sm">
                      {race.venue_name}
                    </span>
                    <span className="text-base sm:text-lg font-black font-mono text-white">
                      {race.race_no}R
                    </span>
                  </div>

                  <span className="flex items-center gap-1 text-xs font-mono text-slate-300 bg-slate-900/90 px-2 py-0.5 rounded border border-slate-800">
                    <Clock className="w-3 h-3 text-slate-400" />
                    <span>{race.deadline_time || '締切未定'} 締切</span>
                  </span>

                  <span className="text-[11px] text-slate-400 hidden sm:inline-block">
                    {race.cluster_name || '標準水面'}
                  </span>

                  {mode === 'daily_sprint' && slotPriorityMap[race.race_id] === 'top' && (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-black bg-cyan-500/20 text-cyan-200 border border-cyan-400/50 font-mono">
                      ★ 同時間帯No.1推奨
                    </span>
                  )}
                  {mode === 'daily_sprint' && slotPriorityMap[race.race_id] === 'sub' && (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-slate-800 text-slate-400 border border-slate-700 font-mono">
                      同時刻サブ候補
                    </span>
                  )}
                </div>

                {/* Right: GOGO / CHANCE / Tier Badge / Hit Result Badge */}
                <div className="flex items-center flex-wrap gap-2">
                  {mode === 'daily_sprint' && onToggleCheckedRace && (race.status.includes('go') || isHit || isMiss) && (
                    <button
                      onClick={() => onToggleCheckedRace(race.race_id)}
                      className={`px-2 py-1 rounded-lg text-[11px] font-bold flex items-center gap-1 transition border ${
                        checkedRaceIds.includes(race.race_id)
                          ? 'bg-indigo-600 text-white border-indigo-400 shadow-sm'
                          : 'bg-slate-900 text-slate-300 hover:text-white border-slate-700 hover:bg-slate-800'
                      }`}
                      title="上の『1日セッション財布ナビ（実弾チェック）』の収支計算に追加・解除します"
                    >
                      {checkedRaceIds.includes(race.race_id) ? (
                        <>
                          <CheckSquare className="w-3 h-3" />
                          <span>参戦済</span>
                        </>
                      ) : (
                        <>
                          <PlusCircle className="w-3 h-3 text-cyan-400" />
                          <span>参戦記録</span>
                        </>
                      )}
                    </button>
                  )}

                  {isGogo ? (
                    <span className={`px-2.5 py-1 rounded-full text-[11px] font-black italic text-white border shadow-[0_0_10px_rgba(236,72,153,0.7)] animate-pulse flex items-center gap-1 ${
                      mode === 'manshu_sniper'
                        ? 'bg-gradient-to-r from-rose-600 to-orange-600 border-rose-400/60'
                        : mode === 'daily_sprint'
                        ? 'bg-gradient-to-r from-cyan-600 to-blue-600 border-cyan-300/60'
                        : 'bg-gradient-to-r from-pink-600 to-purple-600 border-pink-400/60'
                    }`}>
                      <span>
                        {mode === 'manshu_sniper'
                          ? '🔥 激熱万舟!'
                          : mode === 'daily_sprint'
                          ? '⚡ Engine A'
                          : mode === 'golden_baseline'
                          ? '👑 Tier 1'
                          : '🎰 GOGO!'}
                      </span>
                      <span className="not-italic text-[10px] text-amber-200 font-bold hidden sm:inline">
                        {mode === 'manshu_sniper'
                          ? 'Tier1 (回収443%)'
                          : mode === 'daily_sprint'
                          ? 'イン妙味スジ (300円)'
                          : mode === 'golden_baseline'
                          ? '超高EV≧1.38 (回収164%)'
                          : '超激アツ (回収110%)'}
                      </span>
                    </span>
                  ) : isChance ? (
                    <span className="px-2.5 py-1 rounded-full text-[11px] font-black italic bg-gradient-to-r from-amber-500 to-orange-500 text-slate-950 border border-amber-300 shadow-[0_0_10px_rgba(245,158,11,0.6)] animate-pulse flex items-center gap-1">
                      <Star className="w-3 h-3 fill-slate-950 text-slate-950" />
                      <span>
                        {mode === 'manshu_sniper'
                          ? '💣 万舟好機'
                          : mode === 'daily_sprint'
                          ? `⚔️ Engine B (${race.top_boat || 2}号艇軸)`
                          : mode === 'golden_baseline'
                          ? '⭐ Tier 2'
                          : 'CHANCE'}
                      </span>
                      <span className="not-italic text-[10px] text-slate-950 font-bold hidden sm:inline">
                        {mode === 'manshu_sniper'
                          ? 'Tier2 (回収243%)'
                          : mode === 'daily_sprint'
                          ? '割安裏表クロス (300円)'
                          : mode === 'golden_baseline'
                          ? '分散・15倍以下'
                          : '好機 (回収101%)'}
                      </span>
                    </span>
                  ) : mode === 'golden_baseline' && (race.status.includes('go') || isHit || isMiss) ? (
                    <span className="px-2 py-0.5 rounded-full text-[10px] font-bold bg-blue-950 text-blue-300 border border-blue-500/40 font-mono">
                      🎯 Tier 3 (15倍超1点)
                    </span>
                  ) : null}

                  {isResolved ? (
                    isHit ? (
                      profit < 0 ? (
                        <span className="px-2.5 py-1 rounded-lg text-xs font-bold bg-amber-500/20 text-amber-300 border border-amber-500/40 flex items-center gap-1 font-mono">
                          <CheckCircle className="w-3.5 h-3.5 text-amber-400" />
                          <span>💮 的中(ガミ) -{Math.abs(profit).toLocaleString()}円</span>
                        </span>
                      ) : (
                        <span className="px-2.5 py-1 rounded-lg text-xs font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 flex items-center gap-1 font-mono">
                          <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                          <span>💮 的中! {profit > 0 ? `+${profit.toLocaleString()}` : '±0'}円</span>
                        </span>
                      )
                    ) : isMiss ? (
                      <span className="px-2 py-1 rounded-lg text-xs font-medium bg-slate-900 text-slate-400 border border-slate-800 font-mono">
                        💀 収支: -{Math.abs(profit).toLocaleString()}円
                      </span>
                    ) : (
                      <span className="px-2 py-1 rounded-lg text-xs font-medium bg-slate-900 text-slate-500 border border-slate-800">
                        見送り終了
                      </span>
                    )
                  ) : race.status.includes('go') ? (
                    <span className="px-2.5 py-0.5 rounded-lg text-xs font-bold bg-blue-500/20 text-blue-300 border border-blue-500/30 font-mono">
                      🎯 投資GO ({bets.length || race.bets_count || 5}点 / {totalBet.toLocaleString()}円)
                    </span>
                  ) : (
                    <span className="px-2 py-0.5 rounded text-[11px] font-medium bg-slate-900 text-slate-500 border border-slate-800">
                      見送り判定
                    </span>
                  )}

                  {/* Open Detail Modal Button */}
                  <button
                    onClick={() => onSelectRace(race)}
                    className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 hover:text-white transition"
                    title="詳細モーダルを開く"
                  >
                    <ChevronRight className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* Subheader Metrics Bar */}
              <div className="px-3 sm:px-4 py-1.5 bg-slate-950/30 border-b border-white/5 flex flex-wrap items-center justify-between text-[11px] text-slate-400 gap-2">
                <div className="flex items-center flex-wrap gap-3 font-mono">
                  {mode === 'manshu_sniper' && (race as HitFocusedPrediction).b1_drop !== undefined && (race as HitFocusedPrediction).b1_drop !== null ? (
                    <>
                      <span>
                        1号艇市場過信度: <strong className={((race as HitFocusedPrediction).b1_drop || 0) >= 0.06 ? 'text-rose-400' : ((race as HitFocusedPrediction).b1_drop || 0) >= 0.05 ? 'text-amber-300' : 'text-slate-200'}>{(((race as HitFocusedPrediction).b1_drop || 0) * 100).toFixed(1)}%</strong>
                      </span>
                      <span>
                        外枠穴オーバーレイ: <strong className={((race as HitFocusedPrediction).outer_ov || 0) >= 0.05 ? 'text-rose-400' : ((race as HitFocusedPrediction).outer_ov || 0) >= 0.04 ? 'text-amber-300' : 'text-slate-200'}>{(((race as HitFocusedPrediction).outer_ov || 0) * 100).toFixed(1)}%</strong>
                      </span>
                    </>
                  ) : null}
                  {mode === 'daily_sprint' && ((race as HitFocusedPrediction).outer_ov || 0) > 0 ? (
                    <span>
                      {race.top_boat}号艇過小評価: <strong className="text-emerald-300">+{(((race as HitFocusedPrediction).outer_ov || 0) * 100).toFixed(1)}%</strong>
                    </span>
                  ) : null}
                  {mode === 'daily_sprint' && ((race as HitFocusedPrediction).target_cum_prob || 0) > 0 ? (
                    <span>
                      バスケット的中率: <strong className="text-cyan-300">{(((race as HitFocusedPrediction).target_cum_prob || 0) * 100).toFixed(1)}%</strong>
                    </span>
                  ) : null}
                  {p1 && (
                    <span>
                      {mode === 'daily_sprint' ? '1号艇AI勝率' : '本命信頼度(P1)'}: <strong className="text-slate-200">{p1}%</strong>
                    </span>
                  )}
                  {motor !== undefined && motor !== null && motor > 0 && (
                    <span>
                      1号艇モーター: <strong className="text-slate-200">{motor.toFixed(1)}%</strong>
                    </span>
                  )}
                  {expRoi !== undefined && expRoi !== null && expRoi > 0 && (
                    <span>
                      合成期待回収: <strong className={expRoi >= 1.15 ? 'text-pink-300' : expRoi >= 1.05 ? 'text-amber-300' : 'text-slate-200'}>{(expRoi * 100).toFixed(0)}%</strong>
                    </span>
                  )}
                  {synOdds !== undefined && synOdds > 0 && (
                    <span>
                      合成オッズ: <strong className="text-slate-200">{synOdds.toFixed(1)}倍</strong>
                    </span>
                  )}
                </div>

                {isResolved && race.actual_result && (
                  <div className="flex items-center space-x-1.5 font-mono text-xs">
                    <span className="text-slate-400">確定結果:</span>
                    <CombinationDisplay combo={race.actual_result} size="sm" />
                    {race.payout > 0 && (
                      <span className="text-emerald-300 font-bold ml-1">
                        払戻: {race.payout.toLocaleString()}円
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* INLINE BETS AREA: クリックしなくても買い目が一目瞭然 */}
              <div className="p-3 sm:p-4">
                {isLoadingBets && bets.length === 0 ? (
                  <div className="py-6 flex items-center justify-center space-x-2 text-xs text-slate-500 font-mono">
                    <Loader2 className="w-4 h-4 animate-spin text-blue-400" />
                    <span>買い目データを読み込み中...</span>
                  </div>
                ) : bets.length === 0 ? (
                  <div className="py-3 px-4 bg-slate-950/60 rounded-lg border border-slate-800 text-xs text-slate-500 text-center font-mono">
                    買い目データなし（条件未達の見送りレース）
                  </div>
                ) : (
                  <div>
                    {(() => {
                      const plusEvCount = bets.filter((b) => {
                        const evVal = b.ev ?? ((b.prob && b.odds) ? b.prob * b.odds : 0);
                        return evVal >= 1.0;
                      }).length;

                      return (
                        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                          <div className="flex items-center gap-2">
                            <span className="text-xs font-bold text-slate-300 flex items-center gap-1">
                              <Sparkles className="w-3 h-3 text-cyan-400" />
                              <span>推奨買い目配分（全{bets.length}点）</span>
                            </span>
                            {plusEvCount > 0 ? (
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                                EV≧1.00: {plusEvCount}点
                              </span>
                            ) : (
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono text-slate-500 bg-slate-900 border border-slate-800">
                                EV≧1.00なし
                              </span>
                            )}
                          </div>
                          <span className="text-[11px] text-slate-400 font-mono">
                            総配分額: <strong className="text-slate-200">{totalBet.toLocaleString()}円</strong>
                          </span>
                        </div>
                      );
                    })()}

                    {/* Responsive Bets Grid */}
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      {bets.map((bet, idx) => {
                        const isComboHit = isResolved && race.actual_result === bet.combination;
                        const expReturn = bet.expected_return || Math.round(bet.bet_amount * bet.odds);
                        const probPct = (bet.prob || 0) * 100;
                        const evVal = bet.ev ?? ((bet.prob && bet.odds) ? bet.prob * bet.odds : 0);
                        const evBadgeClass =
                          evVal >= 1.25
                            ? 'bg-pink-500/20 text-pink-300 border-pink-500/40 font-bold'
                            : evVal >= 1.0
                            ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30 font-bold'
                            : 'bg-slate-900/90 text-slate-500 border-slate-800';

                        return (
                          <div
                            key={idx}
                            className={`p-2 rounded-lg border transition ${
                              isComboHit
                                ? 'bg-emerald-950/70 border-emerald-400/80 ring-1 ring-emerald-400/60 shadow-md shadow-emerald-950/40'
                                : evVal >= 1.0
                                ? 'bg-slate-950/80 border-slate-700/90 hover:border-emerald-500/50'
                                : 'bg-slate-950/50 border-slate-800/60 hover:border-slate-700'
                            }`}
                          >
                            <div className="flex items-center justify-between">
                              <CombinationDisplay combo={bet.combination} size="sm" />
                              <span className="text-xs font-mono font-bold text-amber-300">
                                {bet.odds.toFixed(1)}倍
                              </span>
                            </div>

                            {/* AI Win Probability & Expected Value (EV) Row */}
                            <div className="flex items-center justify-between text-[10px] mt-1.5 font-mono">
                              <span className="text-slate-400">
                                勝率 <strong className="text-slate-200">{probPct.toFixed(1)}%</strong>
                              </span>
                              <span className={`px-1.5 py-0.5 rounded border ${evBadgeClass}`}>
                                EV {evVal.toFixed(2)}{evVal >= 1.25 ? '🔥' : ''}
                              </span>
                            </div>

                            <div className="flex items-center justify-between text-[11px] mt-1.5 pt-1 border-t border-white/5 font-mono">
                              <span className="text-slate-300">
                                {bet.bet_amount.toLocaleString()}円
                              </span>
                              <span className={isComboHit ? 'text-emerald-300 font-bold' : 'text-slate-400'}>
                                {isComboHit ? '💮 的中!' : `➔ ${expReturn.toLocaleString()}円`}
                              </span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
