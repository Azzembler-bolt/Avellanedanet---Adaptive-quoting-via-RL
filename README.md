# AvellanedaNet — Adaptive Quoting via RL

## Problem
Can a PPO agent learn profitable, risk-controlled market-making in binary prediction markets?

## Theoretical Basis

The reward function is grounded in the **Avellaneda-Stoikov (2008)** framework for optimal market making under inventory risk:

> Avellaneda, M., & Stoikov, S. (2008). *High-frequency trading in a limit order book.* Quantitative Finance, 8(3), 217–224.

The key insight from AS: a market maker's inventory penalty should **scale with time remaining**. At the start of the episode inventory is cheap to hold; as the event resolution approaches, unhedged inventory becomes exponentially riskier. The reward reflects this:

```
reward = fill_pnl
       - γ · |inventory| · (1 + 4 · t/T)   ← AS-style time-adjusted penalty
       - λ · max_drawdown_step
```

Where:
- `fill_pnl` = cash earned from noise traders filling our bid/ask orders (spread captured)
- `t/T` = fraction of episode elapsed (0 → 1)
- `γ = 0.003`, `λ = 0.005`

The agent must learn to quote tight enough to attract fills, while actively flattening inventory as the episode nears resolution — exactly the AS optimal strategy.

## Environment

Custom Gymnasium order book with YES/NO contracts:
- Limit orders (bid/ask) with price, size, and agent tracking
- Market orders from Poisson-distributed noise traders (λ=1.5 per step)
- Transaction fees (0.1%)
- Inventory tracking and mark-to-market PnL
- Event resolution at episode end (YES → $1.00, NO → $0.00)
- True probability drifts via random walk, agent only sees noisy estimate

**Observation space (9-dim):** best\_bid, best\_ask, spread, mid\_price, volatility, order\_imbalance, inventory, time\_remaining, noisy\_prob\_estimate

**Action space (7 discrete):** tight quotes, medium quotes, wide quotes, bid-only, ask-only, cancel all, hold

## Agents

| Agent | Description |
|---|---|
| **PPO** | Neural network (256×256 MLP) trained via Proximal Policy Optimisation, 300k steps across 4 parallel environments |
| **Rule-Based** | Fixed-spread quoting with inventory-based skew — cancel all if \|inventory\| > 10 |
| **Random** | Uniform random action selection — dumbest possible baseline |

## Training

```
Algorithm : PPO (Stable-Baselines3)
Network   : MLP 256 × 256
Envs      : 4 parallel (VecEnv)
Steps     : 300,000
LR        : 3e-4   |   Batch: 128   |   Epochs: 10
GAE λ     : 0.95   |   γ: 0.99     |   Clip: 0.2
```

## Results

| Agent         | Mean PnL | Sharpe     | Max Drawdown | Win Rate |
|---------------|----------|------------|--------------|----------|
| **PPO**       | +2.5559  | **39.075** | **0.0000**   | **100%** |
| Rule-Based    | +2.9531  | 23.312     | 0.0230       | 92%      |
| Random        | +1.8999  | 5.826      | 0.2850       | 65%      |

PPO achieves the highest Sharpe ratio and zero drawdown across 200 evaluation episodes — the RL agent learned a superior risk-adjusted market-making strategy compared to both baselines.

## Usage

```bash
pip install -r requirements.txt
python main.py                          # train + evaluate, saves results.json
python -m streamlit run dashboard.py   # interactive dashboard
```

## Project Structure

```
rl_market_maker/
├── main.py                    # entry point: train + evaluate
├── environment/
│   ├── order_book.py          # limit order book simulation
│   └── market_env.py          # Gymnasium environment (AS-inspired reward)
├── agents/
│   ├── baselines.py           # random + rule-based agents
│   └── rl_agent.py            # PPO/DQN via Stable-Baselines3, VecEnv
├── evaluation/
│   └── metrics.py             # Sharpe, max drawdown, win rate, PnL
├── dashboard.py               # interactive Streamlit dashboard
└── requirements.txt
```

## References

- Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. *arXiv:1707.06347*.
- Raffin, A., et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR*, 22(268), 1–8.
