import json
import numpy as np
from environment.market_env import MarketEnv
from agents.baselines import RandomAgent, RuleBasedMarketMaker
from agents.rl_agent import train_agent, evaluate_agent
from evaluation.metrics import summarize

ENV_KWARGS = {"true_prob": 0.5, "episode_length": 200}


def evaluate_baseline(agent, n_episodes=200):
    results = []
    for ep in range(n_episodes):
        env = MarketEnv(**ENV_KWARGS)
        obs, _ = env.reset(seed=ep)
        done = False
        ep_info = None
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_info = info
        results.append({
            'episode':         ep,
            'final_pnl':       ep_info.get('pnl', 0.0),
            'pnl_history':     ep_info.get('pnl_history', [0.0]),
            'final_inventory': ep_info.get('inventory', 0.0),
        })
    return results


def print_table(results_dict):
    header = f"{'Agent':<16} {'Mean PnL':>10} {'Sharpe':>8} {'MaxDD':>8} {'WinRate':>9}"
    sep = "=" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for name, stats in results_dict.items():
        print(f"{name:<16} {stats['mean_pnl']:>+10.4f} {stats['sharpe']:>8.3f} "
              f"{stats['max_drawdown']:>8.4f} {stats['win_rate']:>8.1%}")
    print(sep)


def main():
    print("=== AvellanedaNet — Adaptive Quoting via RL ===")
    np.random.seed(42)

    print("\n[1/4] Smoke test: 10k steps...")
    smoke_model = train_agent(MarketEnv, ENV_KWARGS, algorithm="PPO", total_timesteps=10_000)
    print("Smoke test passed.\n")

    print("[2/4] Full training: 300k steps PPO  (4 parallel envs, 256x256 network)...")
    ppo_model = train_agent(MarketEnv, ENV_KWARGS, algorithm="PPO", total_timesteps=300_000)
    ppo_model.save("ppo_market_maker")
    print("Model saved to ppo_market_maker.zip\n")

    print("[3/4] Evaluating all agents — 200 episodes each...")
    eval_env = MarketEnv(**ENV_KWARGS)

    ppo_results  = evaluate_agent(ppo_model, eval_env, n_episodes=200)
    rule_results = evaluate_baseline(RuleBasedMarketMaker(), n_episodes=200)
    rand_results = evaluate_baseline(RandomAgent(),           n_episodes=200)

    all_stats = {
        "PPO":       summarize(ppo_results),
        "RuleBased": summarize(rule_results),
        "Random":    summarize(rand_results),
    }

    print("[4/4] Results:")
    print_table(all_stats)

    output = {
        "agents": {
            name: {**stats, "episodes": (
                ppo_results  if name == "PPO"       else
                rule_results if name == "RuleBased" else
                rand_results
            )[:20]}
            for name, stats in all_stats.items()
        }
    }
    with open("results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to results.json")
    print("Run: python -m streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
