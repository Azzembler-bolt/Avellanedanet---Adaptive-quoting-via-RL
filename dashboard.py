import json
import time
import numpy as np
import pandas as pd
import streamlit as st
from stable_baselines3 import PPO

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from environment.market_env import MarketEnv
from agents.baselines import RandomAgent, RuleBasedMarketMaker

st.set_page_config(page_title="AvellanedaNet", layout="wide", page_icon="📈")

ACTION_LABELS = {
    0: "Tight quotes (±0.01)",
    1: "Medium quotes (±0.02)",
    2: "Wide quotes (±0.04)",
    3: "Bid only — bullish",
    4: "Ask only — bearish",
    5: "Cancel all",
    6: "Hold / default quotes",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Controls")

agent_choice = st.sidebar.selectbox(
    "Agent", ["PPO (RL Agent)", "Rule-Based Market Maker", "Random Agent"]
)
true_prob = st.sidebar.slider(
    "True event probability", 0.05, 0.95, 0.50, 0.05,
    help="Hidden from the agent — only a noisy estimate is visible."
)
episode_length = st.sidebar.slider("Episode length (steps)", 50, 400, 200, 50)
seed = st.sidebar.number_input("Random seed", value=42, step=1)

run_btn = st.sidebar.button("▶ Run Episode", type="primary", use_container_width=True)

st.sidebar.divider()
show_benchmark = st.sidebar.checkbox("Show benchmark results", value=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📈 AvellanedaNet — Adaptive Quoting via RL")
st.caption(
    "The agent quotes bid/ask prices on a binary YES/NO contract, "
    "earns the spread when noise traders fill its orders, "
    "and must manage inventory before the event resolves at episode end."
)

# ── Load PPO ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_ppo():
    try:
        return PPO.load("ppo_market_maker")
    except Exception:
        return None

ppo_model = load_ppo()

def run_episode(agent_name, true_prob, episode_length, seed):
    env = MarketEnv(true_prob=true_prob, episode_length=episode_length)
    obs, _ = env.reset(seed=int(seed))

    if agent_name == "PPO (RL Agent)":
        agent = ppo_model
    elif agent_name == "Rule-Based Market Maker":
        agent = RuleBasedMarketMaker()
    else:
        agent = RandomAgent()

    pnl_hist, inv_hist, bid_hist, ask_hist, mid_hist, true_hist = [], [], [], [], [], []
    action_hist, reward_hist = [], []

    done = False
    while not done:
        if isinstance(agent, PPO):
            action_arr, _ = agent.predict(obs, deterministic=True)
            action = int(action_arr)
        else:
            action = agent.act(obs)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        state = env.book.get_state()
        pnl_hist.append(info["pnl"])
        inv_hist.append(info["inventory"])
        bid_hist.append(state["best_bid"])
        ask_hist.append(state["best_ask"])
        mid_hist.append(state["mid_price"])
        true_hist.append(env.true_prob)
        action_hist.append(action)
        reward_hist.append(reward)

    return {
        "pnl":     pnl_hist,
        "inv":     inv_hist,
        "bid":     bid_hist,
        "ask":     ask_hist,
        "mid":     mid_hist,
        "true":    true_hist,
        "actions": action_hist,
        "rewards": reward_hist,
        "final_pnl": pnl_hist[-1],
    }

# ── Run & display ─────────────────────────────────────────────────────────────
if run_btn:
    if agent_choice == "PPO (RL Agent)" and ppo_model is None:
        st.error("ppo_market_maker.zip not found. Run `python main.py` first.")
        st.stop()

    with st.spinner(f"Running full episode ({episode_length} steps)..."):
        result = run_episode(agent_choice, true_prob, episode_length, seed)

    steps = list(range(1, len(result["pnl"]) + 1))

    # ── Summary metrics ───────────────────────────────────────────────────────
    final_pnl  = result["final_pnl"]
    max_inv    = max(abs(v) for v in result["inv"])
    total_rew  = sum(result["rewards"])
    win        = "WIN ✅" if final_pnl > 0 else "LOSS ❌"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final PnL",      f"${final_pnl:+.4f}", win)
    c2.metric("Total Reward",   f"{total_rew:+.4f}")
    c3.metric("Peak Inventory", f"{max_inv:.2f}")
    c4.metric("Steps Run",      len(steps))

    st.divider()

    # ── Row 1: PnL + Spread ───────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("PnL over Episode")
        st.line_chart(
            pd.DataFrame({"PnL ($)": result["pnl"]}, index=steps),
            use_container_width=True,
        )

    with col2:
        st.subheader("Bid / Ask / Mid Price")
        st.line_chart(
            pd.DataFrame({
                "Bid":  result["bid"],
                "Mid":  result["mid"],
                "Ask":  result["ask"],
            }, index=steps),
            use_container_width=True,
        )

    # ── Row 2: Inventory + Market vs True prob ────────────────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Inventory Position")
        st.area_chart(
            pd.DataFrame({"Inventory": result["inv"]}, index=steps),
            use_container_width=True,
        )

    with col4:
        st.subheader("Market Mid Price vs True Probability")
        st.line_chart(
            pd.DataFrame({
                "Mid Price": result["mid"],
                "True Prob": result["true"],
            }, index=steps),
            use_container_width=True,
        )

    # ── Row 3: Action breakdown + Reward curve ────────────────────────────────
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Action Distribution")
        from collections import Counter
        counts = Counter(result["actions"])
        df_act = pd.DataFrame({
            "Action": [ACTION_LABELS[a] for a in sorted(counts)],
            "Count":  [counts[a] for a in sorted(counts)],
        }).set_index("Action")
        st.bar_chart(df_act, use_container_width=True)

    with col6:
        st.subheader("Step-by-Step Reward")
        st.line_chart(
            pd.DataFrame({"Reward": result["rewards"]}, index=steps),
            use_container_width=True,
        )

    # ── Action log (last 20 steps) ────────────────────────────────────────────
    with st.expander("Action log (last 20 steps)"):
        log_rows = []
        n = min(20, len(steps))
        for i in range(-n, 0):
            log_rows.append({
                "Step":    steps[i],
                "Action":  ACTION_LABELS[result["actions"][i]],
                "Reward":  f"{result['rewards'][i]:+.4f}",
                "PnL":     f"${result['pnl'][i]:+.4f}",
                "Inventory": f"{result['inv'][i]:.2f}",
            })
        st.dataframe(pd.DataFrame(log_rows).set_index("Step"), use_container_width=True)

else:
    st.info("👈 Set parameters in the sidebar and click **▶ Run Episode** to simulate.")

# ── Benchmark section ─────────────────────────────────────────────────────────
if show_benchmark:
    st.divider()
    st.subheader("📊 Full Benchmark — 200 Episodes Each")

    try:
        with open("results.json") as f:
            data = json.load(f)["agents"]

        # summary table
        rows = []
        for name, s in data.items():
            rows.append({
                "Agent":        name,
                "Mean PnL":     f"{s['mean_pnl']:+.4f}",
                "Sharpe":       f"{s['sharpe']:.3f}",
                "Max Drawdown": f"{s['max_drawdown']:.4f}",
                "Win Rate":     f"{s['win_rate']:.1%}",
                "Std PnL":      f"{s['std_pnl']:.4f}",
            })
        st.dataframe(pd.DataFrame(rows).set_index("Agent"), use_container_width=True)

        st.divider()
        bc1, bc2, bc3 = st.columns(3)

        with bc1:
            st.subheader("Average PnL Curve")
            curves = {k: v["avg_pnl_curve"] for k, v in data.items() if v.get("avg_pnl_curve")}
            min_len = min(len(v) for v in curves.values())
            st.line_chart(pd.DataFrame({k: v[:min_len] for k, v in curves.items()}),
                          use_container_width=True)

        with bc2:
            st.subheader("Sharpe Ratio")
            st.bar_chart(pd.DataFrame({"Sharpe": {k: v["sharpe"] for k, v in data.items()}}),
                         use_container_width=True)

        with bc3:
            st.subheader("Win Rate")
            st.bar_chart(pd.DataFrame({"Win Rate": {k: v["win_rate"] for k, v in data.items()}}),
                         use_container_width=True)

    except FileNotFoundError:
        st.warning("results.json not found — run `python main.py` to generate benchmark data.")
