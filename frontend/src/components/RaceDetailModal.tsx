import React, { useEffect, useState } from 'react';
import { HitFocusedPrediction, RacePrediction, BetItem, PredictionMode, isGogoLampActive, isChanceLampActive } from '../types';
import { getRaceBets } from '../services/api';
import { X, CheckCircle, AlertCircle, Clock, Zap, DollarSign, Star } from 'lucide-react';

interface RaceDetailModalProps {
  race: HitFocusedPrediction | RacePrediction | null;
  mode: PredictionMode;
  onClose: () => void;
}

import { CombinationDisplay } from './CombinationDisplay';

export const RaceDetailModal: React.FC<RaceDetailModalProps> = ({ race, mode, onClose }) => {
  const [bets, setBets] = useState<BetItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    if (!race) return;

    // Load bets
    let active = true;
    setLoading(true);
    getRaceBets(race.race_id, mode).then((data) => {
      if (active) {
        setBets(data);
        setLoading(false);
      }
    });

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      active = false;
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [race, mode, onClose]);

  if (!race) return null;

  const isResolved = race.is_resolved;
  const isHit = race.hit_status === 'hit';
  const isMiss = race.hit_status === 'miss';
  const isInvested = race.status.includes('go') || isHit || isMiss;
  const totalBet = isInvested ? (race.total_bet || bets.reduce((s, b) => s + b.bet_amount, 0) || 1000) : 0;
  const payout = isInvested ? (race.payout || 0) : 0;
  const profit = isInvested
    ? (typeof race.profit === 'number' ? race.profit : (isResolved ? (isHit ? payout - totalBet : -totalBet) : 0))
    : 0;

  const hasDbFlags = race.is_gogo_lamp !== undefined && race.is_gogo_lamp !== null;
  const isGogo = hasDbFlags
    ? Boolean(race.is_gogo_lamp)
    : (isGogoLampActive(race) ||
        (mode === 'golden_baseline' && isInvested && (bets.some((x) => (x.ev || 0) >= 1.38) || bets.length >= 2 || (race.bets_count || 0) >= 2)));
  const isChance =
    !isGogo &&
    (race.is_chance_lamp !== undefined && race.is_chance_lamp !== null
      ? Boolean(race.is_chance_lamp)
      : (isChanceLampActive(race) ||
          (mode === 'golden_baseline' && isInvested && (bets.length >= 2 || (bets.length === 1 && bets[0].odds <= 15.0)))));
  const minReturn = (race as HitFocusedPrediction).min_return || (bets.length > 0 ? Math.min(...bets.map(b => b.expected_return || Math.round(b.bet_amount * b.odds))) : 0);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-4 bg-slate-950/80 backdrop-blur-sm animate-in fade-in duration-150">
      {/* Modal Card */}
      <div 
        className="bg-slate-900 border border-slate-800 w-full max-w-lg rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[92vh]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="px-4 py-3.5 sm:px-6 bg-slate-950/80 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center space-x-2.5">
            <span className="text-xl">🚤</span>
            <div>
              <div className="flex items-center space-x-2">
                <h3 className="text-base sm:text-lg font-bold text-white">
                  {race.venue_name} {race.race_no}R
                </h3>
                <span className="text-xs px-2 py-0.5 rounded bg-blue-600/20 text-blue-400 font-mono border border-blue-500/30">
                  {mode === 'hit_focused'
                    ? '🎯 的中特化'
                    : mode === 'daily_sprint'
                    ? '⚡ 1日スプリント'
                    : mode === 'manshu_sniper'
                    ? '💣 万舟スナイパー'
                    : '👑 黄金ベースライン'}
                </span>
                {isGogo ? (
                  <span className="px-2 py-0.5 rounded text-[10px] font-black italic bg-gradient-to-r from-pink-600 to-purple-600 text-white border border-pink-400 shadow-[0_0_8px_rgba(236,72,153,0.8)] animate-pulse">
                    {mode === 'manshu_sniper'
                      ? '🔥 激熱万舟 (回収443%)'
                      : mode === 'daily_sprint'
                      ? '⚡ Engine A (イン妙味スジ・300円)'
                      : mode === 'golden_baseline'
                      ? '👑 Tier 1 (超高EV・回収164%)'
                      : '🎰 GOGO! (110%)'}
                  </span>
                ) : isChance ? (
                  <span className="px-2 py-0.5 rounded text-[10px] font-black italic bg-gradient-to-r from-amber-500 to-orange-500 text-slate-950 border border-amber-300 shadow-[0_0_8px_rgba(245,158,11,0.7)] animate-pulse flex items-center gap-0.5">
                    <Star className="w-2.5 h-2.5 fill-slate-950 text-slate-950" />
                    {mode === 'manshu_sniper'
                      ? '💣 万舟好機 (回収243%)'
                      : mode === 'daily_sprint'
                      ? '⚔️ Engine B (割安裏表・300円)'
                      : mode === 'golden_baseline'
                      ? '⭐ Tier 2 (分散・15倍以下)'
                      : 'CHANCE (101%)'}
                  </span>
                ) : mode === 'golden_baseline' && isInvested ? (
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-blue-950 text-blue-300 border border-blue-500/40 font-mono">
                    🎯 Tier 3 (15倍超1点)
                  </span>
                ) : null}
              </div>
              <div className="flex items-center space-x-2 text-xs text-slate-400 mt-0.5">
                <span className="flex items-center gap-1 font-mono">
                  <Clock className="w-3 h-3 text-slate-500" />
                  締切: {race.deadline_time}
                </span>
                <span>•</span>
                <span className="text-slate-300">{race.cluster_name || '標準水面'}</span>
              </div>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-4 sm:p-6 overflow-y-auto space-y-4">
          {/* Result Banner if Resolved */}
          {isResolved && (
            <div
              className={`p-3.5 rounded-xl border flex items-center justify-between ${
                isHit
                  ? (profit < 0
                      ? 'bg-amber-950/40 border-amber-500/50 text-amber-200'
                      : 'bg-emerald-950/60 border-emerald-500/50 text-emerald-200')
                  : isMiss
                  ? 'bg-rose-950/40 border-rose-800/50 text-rose-300'
                  : 'bg-slate-950 border-slate-800 text-slate-400'
              }`}
            >
              <div className="flex items-center space-x-2.5">
                {isHit ? (
                  profit < 0 ? (
                    <div className="p-2 rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/40">
                      <CheckCircle className="w-5 h-5" />
                    </div>
                  ) : (
                    <div className="p-2 rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/40">
                      <CheckCircle className="w-5 h-5" />
                    </div>
                  )
                ) : isMiss ? (
                  <div className="p-2 rounded-full bg-rose-900/40 text-rose-400 border border-rose-700/50">
                    <AlertCircle className="w-5 h-5" />
                  </div>
                ) : (
                  <div className="p-2 rounded-full bg-slate-800 text-slate-400 border border-slate-700">
                    <AlertCircle className="w-5 h-5" />
                  </div>
                )}
                <div>
                  <div className="text-xs text-slate-400 font-semibold">
                    {isInvested ? (isHit && profit < 0 ? '確定着順（トリガミ）' : '確定着順') : 'レース結果（見送り）'}
                  </div>
                  <div className="text-lg font-bold font-mono text-white flex items-center gap-2">
                    {race.actual_result ? (
                      <CombinationDisplay combo={race.actual_result} />
                    ) : (
                      '確定'
                    )}
                  </div>
                </div>
              </div>

              <div className="text-right">
                <div className="text-xs text-slate-400">確定損益</div>
                <div
                  className={`text-lg font-mono font-bold ${
                    profit > 0
                      ? 'text-emerald-400'
                      : profit < 0
                      ? (isHit ? 'text-amber-400' : 'text-rose-400')
                      : 'text-slate-400'
                  }`}
                >
                  {isInvested
                    ? (profit > 0 ? `+${profit.toLocaleString()}円` : profit < 0 ? `-${Math.abs(profit).toLocaleString()}円` : '±0円')
                    : '0円 (見送り)'}
                </div>
                {payout > 0 && isInvested && (
                  <div className="text-[11px] text-slate-400 font-mono">
                    払戻: {payout.toLocaleString()}円
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Strategy / Prediction Info */}
          <div className="grid grid-cols-3 gap-2 text-center bg-slate-950 p-2.5 rounded-xl border border-slate-800 text-xs">
            <div>
              <div className="text-slate-500 text-[10px]">総推奨配分</div>
              <div className="font-mono font-bold text-slate-200 text-sm mt-0.5">
                {totalBet.toLocaleString()}円
              </div>
            </div>
            <div className="border-x border-slate-800 flex flex-col items-center justify-center">
              <div className="text-slate-500 text-[10px]">Tier / ランプ判定</div>
              {isGogo ? (
                <div className="mt-0.5 px-2 py-0.5 rounded-full bg-gradient-to-r from-pink-950 to-purple-950 border border-pink-500 text-pink-300 font-black italic text-[11px] tracking-tight shadow-[0_0_8px_rgba(236,72,153,0.8)] animate-pulse flex items-center gap-1">
                  <span>{mode === 'manshu_sniper' ? '🔥 Tier 1' : mode === 'daily_sprint' ? '⚡ Engine A' : mode === 'golden_baseline' ? '👑 Tier 1' : '🎰 GOGO!'}</span>
                  <span className="text-[9px] not-italic text-amber-300 font-mono">
                    {mode === 'manshu_sniper' ? '回収443%' : mode === 'daily_sprint' ? 'イン妙味300円' : mode === 'golden_baseline' ? '超高EV(回収164%)' : '期待回収110%超'}
                  </span>
                </div>
              ) : isChance ? (
                <div className="mt-0.5 px-2 py-0.5 rounded-full bg-gradient-to-r from-amber-950 to-orange-950 border border-amber-400 text-amber-300 font-black italic text-[11px] tracking-tight shadow-[0_0_8px_rgba(245,158,11,0.7)] animate-pulse flex items-center gap-1">
                  <Star className="w-2.5 h-2.5 fill-amber-300 text-amber-300" />
                  <span>{mode === 'manshu_sniper' ? '💣 Tier 2' : mode === 'daily_sprint' ? '⚔️ Engine B' : mode === 'golden_baseline' ? '⭐ Tier 2' : 'CHANCE'}</span>
                  <span className="text-[9px] not-italic text-amber-200 font-mono">
                    {mode === 'manshu_sniper' ? '回収243%' : mode === 'daily_sprint' ? '裏表クロス300円' : mode === 'golden_baseline' ? '分散・15倍以下' : '期待回収101%超'}
                  </span>
                </div>
              ) : mode === 'golden_baseline' && isInvested ? (
                <div className="text-xs font-mono text-blue-300 mt-0.5 font-bold">
                  🎯 Tier 3 (15倍超1点)
                </div>
              ) : (
                <div className="text-xs font-mono text-slate-400 mt-0.5 font-medium">
                  {mode === 'hit_focused' ? '的中率重視 (通常)' : '見送り (Pass)'}
                </div>
              )}
            </div>
            <div>
              <div className="text-slate-500 text-[10px]">最低払戻想定</div>
              <div className="font-mono font-bold text-emerald-400 text-sm mt-0.5">
                {minReturn > 0 ? `${minReturn.toLocaleString()}円` : `${bets.length || race.bets_count || 5}点`}
              </div>
            </div>
          </div>

          {/* Bets Table */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <h4 className="text-xs font-bold text-slate-300 flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-blue-400" />
                <span>推奨買い目配分表（動的ダッチング）</span>
              </h4>
              <span className="text-[11px] text-slate-500 font-mono">全{bets.length}点・動的傾斜</span>
            </div>

            {loading ? (
              <div className="py-8 text-center text-xs text-slate-500">
                買い目データを読み込み中...
              </div>
            ) : bets.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500 bg-slate-950 rounded-xl border border-slate-800">
                買い目データが登録されていません
              </div>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-slate-800">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="bg-slate-950 border-b border-slate-800 text-[11px] text-slate-400 font-mono">
                      <th className="py-2 px-2.5">組番</th>
                      <th className="py-2 px-2 text-right">AI勝率</th>
                      <th className="py-2 px-2 text-right">オッズ</th>
                      <th className="py-2 px-2 text-right">EV</th>
                      <th className="py-2 px-2.5 text-right">配分額</th>
                      <th className="py-2 px-2.5 text-right">期待払戻</th>
                      <th className="py-2 px-2 text-center">結果</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 bg-slate-900/40">
                    {bets.map((bet, idx) => {
                      const isComboHit = isResolved && race.actual_result === bet.combination;
                      const expReturn = bet.expected_return || Math.round(bet.bet_amount * bet.odds);
                      const probPct = (bet.prob || 0) * 100;
                      const evVal = bet.ev ?? ((bet.prob && bet.odds) ? bet.prob * bet.odds : 0);
                      const evClass =
                        evVal >= 1.25
                          ? 'text-pink-300 font-bold'
                          : evVal >= 1.0
                          ? 'text-emerald-300 font-bold'
                          : 'text-slate-500';

                      return (
                        <tr
                          key={idx}
                          className={`transition ${
                            isComboHit
                              ? 'bg-emerald-950/60 font-semibold'
                              : 'hover:bg-slate-800/40'
                          }`}
                        >
                          <td className="py-2 px-2.5 font-mono">
                            <div className="flex items-center space-x-2">
                              <CombinationDisplay combo={bet.combination} />
                            </div>
                          </td>
                          <td className="py-2 px-2 text-right font-mono text-slate-300">
                            {probPct.toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-right font-mono text-amber-300 font-medium">
                            {bet.odds.toFixed(1)}
                          </td>
                          <td className={`py-2 px-2 text-right font-mono ${evClass}`}>
                            {evVal.toFixed(2)}{evVal >= 1.25 ? '🔥' : ''}
                          </td>
                          <td className="py-2 px-2.5 text-right font-mono text-slate-200">
                            {bet.bet_amount.toLocaleString()}円
                          </td>
                          <td className="py-2 px-2.5 text-right font-mono text-emerald-300">
                            {expReturn.toLocaleString()}円
                          </td>
                          <td className="py-2 px-2 text-center">
                            {isComboHit ? (
                              <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-emerald-500 text-slate-950">
                                的中
                              </span>
                            ) : (
                              <span className="text-slate-600 text-[11px]">-</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>

        {/* Modal Footer */}
        <div className="px-4 py-3 bg-slate-950 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
          <span className="flex items-center gap-1 font-mono text-[11px]">
            <DollarSign className="w-3.5 h-3.5 text-amber-400" />
            回収想定: 払戻金の均等化済み
          </span>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 transition font-medium"
          >
            閉じる
          </button>
        </div>
      </div>
    </div>
  );
};
