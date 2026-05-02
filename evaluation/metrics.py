import numpy as np


def sharpe_ratio(returns, risk_free=0.0):
    returns = np.array(returns)
    if len(returns) < 2:
        return 0.0
    excess = returns - risk_free
    std = np.std(excess)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252))


def max_drawdown(pnl_curve):
    pnl = np.array(pnl_curve)
    if len(pnl) == 0:
        return 0.0
    peak = np.maximum.accumulate(pnl)
    drawdown = peak - pnl
    return float(np.max(drawdown))


def win_rate(episode_results):
    if not episode_results:
        return 0.0
    wins = sum(1 for r in episode_results if r['final_pnl'] > 0)
    return wins / len(episode_results)


def summarize(episode_results):
    pnls = [r['final_pnl'] for r in episode_results]
    # per-episode returns for Sharpe
    returns = np.array(pnls)
    # aggregate pnl curve: mean across episodes at each timestep
    all_curves = [r['pnl_history'] for r in episode_results]
    min_len = min(len(c) for c in all_curves)
    avg_curve = np.mean([c[:min_len] for c in all_curves], axis=0).tolist()

    return {
        'mean_pnl': float(np.mean(pnls)),
        'std_pnl': float(np.std(pnls)),
        'sharpe': sharpe_ratio(pnls),
        'max_drawdown': max_drawdown(avg_curve),
        'win_rate': win_rate(episode_results),
        'avg_pnl_curve': avg_curve,
    }
