import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { PredictionMode, ViewLayout, HitFocusedPrediction, RacePrediction, DashboardStats } from './types';
import { getHitFocusedPredictions, getGoldenPredictions, getManshuPredictions, getSprintPredictions, getTodayDateStr } from './services/api';
import { Header } from './components/Header';
import { StrategyGuide } from './components/StrategyGuide';
import { SummaryStats } from './components/SummaryStats';
import { SessionWalletNav, WalletTrackMode } from './components/SessionWalletNav';
import { VenueGrid } from './components/VenueGrid';
import { TimelineFeed } from './components/TimelineFeed';
import { RaceDetailModal } from './components/RaceDetailModal';
import { Loader2, LayoutGrid, Zap } from 'lucide-react';

export const App: React.FC = () => {
  const [mode, setMode] = useState<PredictionMode>('hit_focused');
  const [viewLayout, setViewLayout] = useState<ViewLayout>(() => {
    const saved = localStorage.getItem('boatrace_view_layout');
    return saved === 'grid' || saved === 'timeline' ? saved : 'timeline';
  });
  const [selectedDate, setSelectedDate] = useState<string>(getTodayDateStr());
  const [races, setRaces] = useState<(HitFocusedPrediction | RacePrediction)[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);
  const [selectedRace, setSelectedRace] = useState<HitFocusedPrediction | RacePrediction | null>(null);

  // 1日スプリント用 Hit & Lock セッション財布状態 (localStorage永続化)
  const [sprintBudget, setSprintBudget] = useState<number>(() => {
    const v = Number(localStorage.getItem('boatrace_sprint_budget'));
    return v === 3000 || v === 5000 || v === 10000 ? v : 3000;
  });
  const [walletTrackMode, setWalletTrackMode] = useState<WalletTrackMode>(() => {
    const saved = localStorage.getItem('boatrace_sprint_track_mode');
    return saved === 'manual' ? 'manual' : 'auto_noon';
  });
  const [afternoonOnly, setAfternoonOnly] = useState<boolean>(true);
  const [checkedByDate, setCheckedByDate] = useState<Record<string, string[]>>(() => {
    try {
      const raw = localStorage.getItem('boatrace_sprint_checked');
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  });

  const handleSprintBudgetChange = (b: number) => {
    setSprintBudget(b);
    localStorage.setItem('boatrace_sprint_budget', String(b));
  };

  const handleWalletTrackModeChange = (m: WalletTrackMode) => {
    setWalletTrackMode(m);
    localStorage.setItem('boatrace_sprint_track_mode', m);
  };

  const checkedRaceIds = checkedByDate[selectedDate] || [];

  const handleToggleCheckedRace = (raceId: string) => {
    setCheckedByDate((prev) => {
      const cur = prev[selectedDate] || [];
      const nextList = cur.includes(raceId) ? cur.filter((x) => x !== raceId) : [...cur, raceId];
      const nextObj = { ...prev, [selectedDate]: nextList };
      localStorage.setItem('boatrace_sprint_checked', JSON.stringify(nextObj));
      return nextObj;
    });
    if (walletTrackMode !== 'manual') {
      handleWalletTrackModeChange('manual');
    }
  };

  const handleResetManualChecked = () => {
    setCheckedByDate((prev) => {
      const nextObj = { ...prev, [selectedDate]: [] };
      localStorage.setItem('boatrace_sprint_checked', JSON.stringify(nextObj));
      return nextObj;
    });
  };

  const handleViewLayoutChange = (layout: ViewLayout) => {
    setViewLayout(layout);
    localStorage.setItem('boatrace_view_layout', layout);
  };

  // Fetch races function
  const loadData = useCallback(async () => {
    setIsLoading(true);
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.getRegistrations().then((regs) => {
        regs.forEach((r) => r.update().catch(() => {}));
      }).catch(() => {});
    }
    try {
      if (mode === 'hit_focused') {
        const data = await getHitFocusedPredictions(selectedDate);
        setRaces(data);
      } else if (mode === 'daily_sprint') {
        const data = await getSprintPredictions(selectedDate);
        setRaces(data);
      } else if (mode === 'manshu_sniper') {
        const data = await getManshuPredictions(selectedDate);
        setRaces(data);
      } else {
        const data = await getGoldenPredictions(selectedDate);
        setRaces(data);
      }
      setLastUpdated(new Date());
    } catch (err) {
      console.error('Error loading data:', err);
    } finally {
      setIsLoading(false);
    }
  }, [mode, selectedDate]);

  // Initial load and periodic refresh (every 30s)
  useEffect(() => {
    loadData();
    const interval = setInterval(loadData, 30000);
    return () => clearInterval(interval);
  }, [loadData]);

  // Helper: check if a race is an actual investment race (not skipped / passed)
  const isInvestmentRace = (r: HitFocusedPrediction | RacePrediction): boolean => {
    // Only GO sign races or races that actually had bets settled as hit/miss
    return r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss';
  };

  // Compute stats for current mode & date
  const stats = useMemo<DashboardStats>(() => {
    const totalRaces = races.length;
    // Investment target races (only actual GO or bet races)
    const targetRaces = races.filter(isInvestmentRace);
    const investmentRaces = targetRaces.length;

    // Resolved among investment races
    const resolvedTargets = targetRaces.filter((r) => r.is_resolved);
    const resolvedRaces = resolvedTargets.length;

    const hitCount = resolvedTargets.filter((r) => r.hit_status === 'hit').length;
    const missCount = resolvedTargets.filter((r) => r.hit_status === 'miss').length;
    const hitRate = (hitCount + missCount) > 0 ? (hitCount / (hitCount + missCount)) * 100 : 0;

    // Total bet: only count resolved investment races
    const totalBet = resolvedTargets.reduce((sum, r) => sum + (r.total_bet || (typeof r.profit === 'number' && r.profit < 0 ? Math.abs(r.profit) : 1000)), 0);
    const totalPayout = resolvedTargets.reduce((sum, r) => sum + (r.payout || 0), 0);
    
    // Net profit: strictly sum profits of resolved investment races
    const netProfit = resolvedTargets.reduce((sum, r) => {
      if (typeof r.profit === 'number') {
        return sum + r.profit;
      }
      if (r.hit_status === 'hit') {
        return sum + ((r.payout || 0) - (r.total_bet || 1000));
      }
      if (r.hit_status === 'miss') {
        return sum - (r.total_bet || 1000);
      }
      return sum;
    }, 0);

    const recoveryRate = totalBet > 0 ? (totalPayout / totalBet) * 100 : 0;

    return {
      totalRaces,
      investmentRaces,
      resolvedRaces,
      hitCount,
      missCount,
      hitRate,
      totalBet,
      totalPayout,
      netProfit,
      recoveryRate,
    };
  }, [races]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col selection:bg-blue-600 selection:text-white">
      {/* 1. Header with Mode & Date & Refresh */}
      <Header
        mode={mode}
        onModeChange={setMode}
        selectedDate={selectedDate}
        onDateChange={setSelectedDate}
        onRefresh={loadData}
        isLoading={isLoading}
        lastUpdated={lastUpdated}
      />

      {/* 2. Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-3 sm:px-6 py-4 space-y-4 sm:space-y-6">
        {/* Strategy Guide Banner (Accordion) */}
        <StrategyGuide mode={mode} />

        {/* 1日スプリント専用: Hit & Lock セッション財布ナビ */}
        {mode === 'daily_sprint' && (
          <SessionWalletNav
            selectedDate={selectedDate}
            races={races}
            budget={sprintBudget}
            onBudgetChange={handleSprintBudgetChange}
            trackMode={walletTrackMode}
            onTrackModeChange={handleWalletTrackModeChange}
            afternoonOnly={afternoonOnly}
            onAfternoonOnlyChange={setAfternoonOnly}
            checkedRaceIds={checkedRaceIds}
            onResetManual={handleResetManualChecked}
          />
        )}

        {/* Dashboard Summary Stats */}
        <SummaryStats stats={stats} />

        {/* Loading Indicator bar */}
        {isLoading && races.length === 0 && (
          <div className="py-20 flex flex-col items-center justify-center space-y-3">
            <Loader2 className="w-8 h-8 text-blue-500 animate-spin" />
            <p className="text-xs text-slate-400 font-mono tracking-wider">
              Supabaseからデータを取得中...
            </p>
          </div>
        )}

        {/* View Layout Switcher (会場別グリッド vs 最新タイムライン) */}
        <div className="flex items-center justify-between bg-slate-900/90 p-1.5 rounded-xl border border-slate-800 shadow-sm">
          <div className="flex items-center space-x-1.5 w-full sm:w-auto">
            <button
              onClick={() => handleViewLayoutChange('timeline')}
              className={`flex-1 sm:flex-initial flex items-center justify-center space-x-2 px-3.5 py-1.5 rounded-lg text-xs font-bold transition ${
                viewLayout === 'timeline'
                  ? 'bg-gradient-to-r from-blue-600 via-indigo-600 to-purple-600 text-white shadow-md shadow-blue-900/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
              }`}
            >
              <Zap className="w-3.5 h-3.5 text-amber-300" />
              <span>⚡ 最新タイムライン (買い目直見)</span>
              <span className="hidden sm:inline-block px-1.5 py-0.2 rounded-full text-[10px] bg-white/20 text-white font-mono">
                新着順
              </span>
            </button>

            <button
              onClick={() => handleViewLayoutChange('grid')}
              className={`flex-1 sm:flex-initial flex items-center justify-center space-x-2 px-3.5 py-1.5 rounded-lg text-xs font-bold transition ${
                viewLayout === 'grid'
                  ? 'bg-blue-600 text-white shadow-md shadow-blue-900/40'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
              }`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
              <span>🏢 会場別グリッド</span>
            </button>
          </div>

          <div className="hidden md:flex items-center text-xs text-slate-500 font-mono pr-2">
            {viewLayout === 'timeline' ? '全場横断・最新順で買い目を即時確認' : '会場コード順・1R〜12Rパネル表示'}
          </div>
        </div>

        {/* Dynamic View Rendering: Timeline Feed vs Venue Grid */}
        {viewLayout === 'timeline' ? (
          <TimelineFeed
            races={races}
            mode={mode}
            onSelectRace={(race) => setSelectedRace(race)}
            checkedRaceIds={checkedRaceIds}
            onToggleCheckedRace={handleToggleCheckedRace}
          />
        ) : (
          <VenueGrid
            races={races}
            selectedRaceId={selectedRace?.race_id}
            onSelectRace={(race) => setSelectedRace(race)}
          />
        )}
      </main>

      {/* 3. Fast Detail Modal */}
      <RaceDetailModal
        race={selectedRace}
        mode={mode}
        onClose={() => setSelectedRace(null)}
      />

      {/* 4. Footer */}
      <footer className="bg-slate-950 border-t border-slate-900 py-4 px-4 text-center text-xs text-slate-500 font-mono">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>BOATRACE AI Edge Prediction System</span>
          <span className="text-slate-600">
            Powered by Cloudflare Pages + Vite React + Supabase Direct REST
          </span>
        </div>
      </footer>
    </div>
  );
};
