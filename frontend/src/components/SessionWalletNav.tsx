import React, { useMemo } from 'react';
import { HitFocusedPrediction, RacePrediction } from '../types';
import { Lock, ShieldAlert, Wallet, PlayCircle, Trophy, RotateCcw, Sun, CheckSquare } from 'lucide-react';

export type WalletTrackMode = 'auto_noon' | 'manual';

interface SessionWalletNavProps {
  selectedDate: string;
  races: (HitFocusedPrediction | RacePrediction)[];
  budget: number;
  onBudgetChange: (b: number) => void;
  trackMode: WalletTrackMode;
  onTrackModeChange: (m: WalletTrackMode) => void;
  afternoonOnly: boolean;
  onAfternoonOnlyChange: (v: boolean) => void;
  checkedRaceIds: string[];
  onResetManual: () => void;
}

const parseDeadlineMins = (dl?: string | null, rno?: number): number => {
  if (dl) {
    const cleaned = dl.replace(/[^0-9:]/g, '');
    const parts = cleaned.split(':').map(Number);
    if (parts.length >= 2 && !isNaN(parts[0]) && !isNaN(parts[1])) {
      return parts[0] * 60 + parts[1];
    }
  }
  return rno && rno >= 5 ? 750 : 660;
};

export const SessionWalletNav: React.FC<SessionWalletNavProps> = ({
  selectedDate,
  races,
  budget,
  onBudgetChange,
  trackMode,
  onTrackModeChange,
  afternoonOnly,
  onAfternoonOnlyChange,
  checkedRaceIds,
  onResetManual,
}) => {
  // Budget-scaled Hit & Lock thresholds (matching 99-day Blind OOT verified ratios)
  const lockTrigger = budget >= 10000 ? 1800 : 1200;
  const lockedFloor = budget >= 10000 ? 1200 : 800;
  const stopLossLimit = budget <= 3000 ? -1800 : budget <= 5000 ? -2500 : -3600;
  const baseBet = 300;

  // Replay session chronologically to determine current PnL, peak PnL, lock activation, and next-bet allowance
  const session = useMemo(() => {
    const goRaces = races.filter(
      (r) => r.status.includes('go') || r.hit_status === 'hit' || r.hit_status === 'miss'
    );

    const targetList = goRaces
      .filter((r) => {
        if (trackMode === 'manual') {
          return checkedRaceIds.includes(r.race_id);
        }
        if (afternoonOnly) {
          return parseDeadlineMins(r.deadline_time, r.race_no) >= 720; // >= 12:00
        }
        return true;
      })
      .sort((a, b) => {
        const ma = parseDeadlineMins(a.deadline_time, a.race_no);
        const mb = parseDeadlineMins(b.deadline_time, b.race_no);
        return ma - mb || a.venue_code - b.venue_code || a.race_no - b.race_no;
      });

    let currentPnl = 0;
    let peakPnl = 0;
    let isLocked = false;
    let stoppedReason: 'none' | 'win_lock_complete' | 'stop_loss' = 'none';
    let playedResolved = 0;
    let pendingCount = 0;
    let hitCount = 0;

    for (const r of targetList) {
      if (!r.is_resolved) {
        pendingCount += 1;
        continue;
      }
      // In auto simulation mode, stop replaying after stop condition would have halted further bets
      if (trackMode === 'auto_noon' && stoppedReason !== 'none') {
        continue;
      }

      const betAmt = r.total_bet || 300;
      const raceProf =
        typeof r.profit === 'number'
          ? r.profit
          : r.hit_status === 'hit'
          ? (r.payout || 0) - betAmt
          : r.hit_status === 'miss'
          ? -betAmt
          : 0;

      if (trackMode === 'auto_noon' && isLocked && currentPnl - betAmt < lockedFloor) {
        stoppedReason = 'win_lock_complete';
        continue;
      }

      currentPnl += raceProf;
      playedResolved += 1;
      if (r.hit_status === 'hit') hitCount += 1;
      if (currentPnl > peakPnl) peakPnl = currentPnl;

      if (!isLocked && currentPnl >= lockTrigger) {
        isLocked = true;
      }
      if (currentPnl <= stopLossLimit) {
        stoppedReason = 'stop_loss';
      } else if (isLocked && currentPnl - baseBet < lockedFloor) {
        stoppedReason = 'win_lock_complete';
      }
    }

    const houseSurplus = isLocked ? Math.max(0, currentPnl - lockedFloor) : 0;
    const remainingToLock = Math.max(0, lockTrigger - currentPnl);
    const remainingBeforeStopLoss = Math.max(0, currentPnl - stopLossLimit);

    let statusState: 'play_ok' | 'house_money' | 'win_stop' | 'loss_stop' = 'play_ok';
    if (stoppedReason === 'stop_loss' || currentPnl <= stopLossLimit) {
      statusState = 'loss_stop';
    } else if (isLocked && currentPnl - baseBet < lockedFloor) {
      statusState = 'win_stop';
    } else if (isLocked) {
      statusState = 'house_money';
    }

    return {
      currentPnl,
      peakPnl,
      isLocked,
      houseSurplus,
      remainingToLock,
      remainingBeforeStopLoss,
      playedResolved,
      pendingCount,
      hitCount,
      statusState,
    };
  }, [races, trackMode, afternoonOnly, checkedRaceIds, lockTrigger, lockedFloor, stopLossLimit]);

  return (
    <div className="bg-gradient-to-br from-cyan-950/50 via-slate-900/95 to-emerald-950/40 border border-cyan-500/40 rounded-2xl p-3.5 sm:p-5 shadow-xl space-y-3.5">
      {/* Top Row: Title + Budget Selector + Mode Toggle */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3 border-b border-white/10 pb-3">
        <div className="flex items-center space-x-2.5">
          <div className="p-2 rounded-xl bg-cyan-500/20 text-cyan-300 border border-cyan-400/40 shadow-[0_0_12px_rgba(6,182,212,0.3)]">
            <Wallet className="w-5 h-5" />
          </div>
          <div>
            <div className="flex items-center flex-wrap gap-2">
              <h3 className="text-sm sm:text-base font-black text-white tracking-tight">
                🔒 1日セッション財布ナビ（Hit & Lock 勝ち逃げポケット）
              </h3>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-bold bg-cyan-500/20 text-cyan-300 border border-cyan-400/40">
                {selectedDate} • 1R 300円固定
              </span>
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">
              +{lockTrigger.toLocaleString()}円到達で <strong className="text-emerald-300">+{lockedFloor.toLocaleString()}円を確定ロック</strong> し、以降は余剰利益だけでノーリスク続行！
            </p>
          </div>
        </div>

        {/* Controls: Budget & Tracking Mode */}
        <div className="flex flex-wrap items-center gap-2">
          {/* 1-Day Budget Picker */}
          <div className="flex items-center bg-slate-950/90 p-1 rounded-xl border border-slate-800 text-xs">
            <span className="px-2 text-[11px] text-slate-400 font-semibold">1日予算:</span>
            {[3000, 5000, 10000].map((b) => (
              <button
                key={b}
                onClick={() => onBudgetChange(b)}
                className={`px-2.5 py-1 rounded-lg font-mono font-bold transition ${
                  budget === b
                    ? 'bg-cyan-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {b.toLocaleString()}円
              </button>
            ))}
          </div>

          {/* Auto vs Manual Check Mode */}
          <div className="flex items-center bg-slate-950/90 p-1 rounded-xl border border-slate-800 text-xs">
            <button
              onClick={() => onTrackModeChange('auto_noon')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-lg font-semibold transition ${
                trackMode === 'auto_noon'
                  ? 'bg-emerald-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Sun className="w-3.5 h-3.5" />
              <span>自動集計</span>
            </button>
            <button
              onClick={() => onTrackModeChange('manual')}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-lg font-semibold transition ${
                trackMode === 'manual'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <CheckSquare className="w-3.5 h-3.5" />
              <span>実弾チェック ({checkedRaceIds.length})</span>
            </button>
          </div>

          {trackMode === 'auto_noon' ? (
            <button
              onClick={() => onAfternoonOnlyChange(!afternoonOnly)}
              className={`px-2.5 py-1.5 rounded-xl text-[11px] font-bold border transition ${
                afternoonOnly
                  ? 'bg-amber-500/20 text-amber-300 border-amber-400/50'
                  : 'bg-slate-950 text-slate-400 border-slate-800'
              }`}
              title="昼12:00以降に締切のレースのみを対象にHit&Lockをシミュレーションします"
            >
              {afternoonOnly ? '☀️ 12:00以降のみON' : '🕒 朝から全戦集計中'}
            </button>
          ) : (
            checkedRaceIds.length > 0 && (
              <button
                onClick={onResetManual}
                className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-[11px] font-medium bg-slate-950 hover:bg-slate-800 text-slate-400 hover:text-white border border-slate-800 transition"
              >
                <RotateCcw className="w-3 h-3" />
                <span>リセット</span>
              </button>
            )
          )}
        </div>
      </div>

      {/* Live Action Verdict Banner */}
      {session.statusState === 'house_money' && (
        <div className="p-3 rounded-xl bg-emerald-950/70 border border-emerald-400/70 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 shadow-[0_0_15px_rgba(16,185,129,0.25)]">
          <div className="flex items-center space-x-2.5">
            <Lock className="w-5 h-5 text-emerald-300 shrink-0 animate-bounce" />
            <div>
              <div className="text-xs sm:text-sm font-black text-emerald-200">
                🔒 勝ち逃げ確定ロック発動中！（+{lockedFloor.toLocaleString()}円 はポケット確保済）
              </div>
              <div className="text-[11px] text-emerald-300/90">
                現在余剰利益 <strong>+{session.houseSurplus.toLocaleString()}円</strong> ➔ 300円以上あるため、<strong>次のGOレースもノーリスク（浮き分のみ）で参戦OK！</strong>
              </div>
            </div>
          </div>
          <span className="px-3 py-1 rounded-lg bg-emerald-500 text-slate-950 font-black text-xs font-mono self-start sm:self-center">
            次戦: 300円 参戦OK
          </span>
        </div>
      )}

      {session.statusState === 'win_stop' && (
        <div className="p-3 rounded-xl bg-gradient-to-r from-amber-950/80 via-emerald-950/80 to-amber-950/80 border border-amber-400 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 shadow-[0_0_15px_rgba(245,158,11,0.3)]">
          <div className="flex items-center space-x-2.5">
            <Trophy className="w-5 h-5 text-amber-300 shrink-0" />
            <div>
              <div className="text-xs sm:text-sm font-black text-amber-200">
                🏆 本日の勝ち逃げ完了ストップ！（確定収支 +{session.currentPnl.toLocaleString()}円 勝利！）
              </div>
              <div className="text-[11px] text-amber-100/80">
                一度 +{lockTrigger.toLocaleString()}円 に到達後、余剰枠を使い切りました。今日はここで終了すれば<strong>100%プラス帰宅確定</strong>です！
              </div>
            </div>
          </div>
          <span className="px-3 py-1 rounded-lg bg-amber-400 text-slate-950 font-black text-xs font-mono self-start sm:self-center">
            本日プラス終了！
          </span>
        </div>
      )}

      {session.statusState === 'loss_stop' && (
        <div className="p-3 rounded-xl bg-rose-950/80 border border-rose-500/70 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div className="flex items-center space-x-2.5">
            <ShieldAlert className="w-5 h-5 text-rose-400 shrink-0" />
            <div>
              <div className="text-xs sm:text-sm font-black text-rose-200">
                🛡️ 本日の損切り防衛ライン到達（当日収支 {session.currentPnl.toLocaleString()}円）
              </div>
              <div className="text-[11px] text-rose-300/90">
                残りの軍資金（{Math.max(0, budget + session.currentPnl).toLocaleString()}円）を次回に残すため、本日は追わずにストップしてください。
              </div>
            </div>
          </div>
          <span className="px-3 py-1 rounded-lg bg-rose-600 text-white font-black text-xs font-mono self-start sm:self-center">
            防衛ストップ
          </span>
        </div>
      )}

      {session.statusState === 'play_ok' && (
        <div className="p-3 rounded-xl bg-slate-950/80 border border-cyan-500/30 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div className="flex items-center space-x-2.5">
            <PlayCircle className="w-5 h-5 text-cyan-400 shrink-0" />
            <div>
              <div className="text-xs sm:text-sm font-bold text-slate-100">
                🟢 通常参戦モード：次の `⚡ GO` レース（★時間帯最優先）に <span className="text-cyan-300 font-mono">300円</span> で参戦
              </div>
              <div className="text-[11px] text-slate-400">
                {trackMode === 'manual' && checkedRaceIds.length === 0
                  ? '下のレースカードの「＋参戦記録」を押すと、あなた専用の実弾財布としてロック・損切りを自動計算します。'
                  : `利益ロック発動 (+${lockTrigger.toLocaleString()}円) まであと ${session.remainingToLock.toLocaleString()}円 ／ 防衛ラインまで残り ${session.remainingBeforeStopLoss.toLocaleString()}円`}
              </div>
            </div>
          </div>
          <span className="px-3 py-1 rounded-lg bg-cyan-600/30 text-cyan-200 border border-cyan-400/40 font-bold text-xs font-mono self-start sm:self-center">
            1R = 300円 (2〜3点)
          </span>
        </div>
      )}

      {/* 4 Mini Gauges */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono">
        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] text-slate-400">セッション現在収支</div>
          <div className={`text-base font-black mt-0.5 ${session.currentPnl > 0 ? 'text-emerald-400' : session.currentPnl < 0 ? 'text-rose-400' : 'text-slate-200'}`}>
            {session.currentPnl > 0 ? `+${session.currentPnl.toLocaleString()}` : session.currentPnl.toLocaleString()}円
          </div>
          <div className="text-[10px] text-slate-500">残高目安: {(budget + session.currentPnl).toLocaleString()}円</div>
        </div>

        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] text-slate-400">🔒 確定ロック状態</div>
          <div className={`text-base font-black mt-0.5 ${session.isLocked ? 'text-emerald-300' : 'text-slate-400'}`}>
            {session.isLocked ? `+${lockedFloor.toLocaleString()}円 確保!` : '未発動'}
          </div>
          <div className="text-[10px] text-slate-500">発動ライン: +{lockTrigger.toLocaleString()}円</div>
        </div>

        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] text-slate-400">参戦・的中カウント</div>
          <div className="text-base font-black text-cyan-300 mt-0.5">
            {session.hitCount}勝 / {session.playedResolved}戦
          </div>
          <div className="text-[10px] text-slate-500">結果待ち: {session.pendingCount}R</div>
        </div>

        <div className="bg-slate-950/70 border border-slate-800 rounded-xl p-2.5">
          <div className="text-[10px] text-slate-400">🛡️ 本日の損切防衛枠</div>
          <div className="text-base font-black text-amber-300 mt-0.5">
            {stopLossLimit.toLocaleString()}円
          </div>
          <div className="text-[10px] text-slate-500">99日検証到達率: 1.0%</div>
        </div>
      </div>
    </div>
  );
};
