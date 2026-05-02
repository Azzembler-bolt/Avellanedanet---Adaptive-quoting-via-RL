import numpy as np
import gymnasium as gym
from gymnasium import spaces
from .order_book import OrderBook


class MarketEnv(gym.Env):
    """
    Binary prediction market environment.

    Reward is shaped after Avellaneda-Stoikov (2008):
      - Directly reward realised fill PnL (spread captured from noise traders)
      - Penalise inventory with a coefficient that grows as the episode ends
        (inventory is increasingly dangerous when less time remains to flatten)
      - Small drawdown penalty for risk control
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, true_prob=0.5, episode_length=200):
        super().__init__()
        self.episode_length = episode_length
        self.initial_true_prob = true_prob

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(9,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(7)
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        self.true_prob = self.initial_true_prob
        self.t = 0
        self.book = OrderBook(fee_rate=0.001)
        self.agent_id = "rl_agent"
        self.initial_cash = 100.0
        self.book.cash[self.agent_id] = self.initial_cash
        self.price_history = [self.true_prob]
        self.peak_value = self.initial_cash
        self.episode_pnl = []

        self._seed_background_liquidity()
        return self._get_obs(), {}

    def _seed_background_liquidity(self):
        mid = self.true_prob
        for i in range(3):
            self.book.place_limit_order('bid', max(0.01, mid - 0.06 - i * 0.03), 3.0, 'background')
            self.book.place_limit_order('ask', min(0.99, mid + 0.06 + i * 0.03), 3.0, 'background')

    def _get_obs(self):
        state = self.book.get_state()
        best_bid  = state['best_bid']
        best_ask  = state['best_ask']
        spread    = state['spread']
        mid_price = state['mid_price']
        imbalance = state['order_imbalance']

        recent_vol = (float(np.std(np.diff(self.price_history[-10:])))
                      if len(self.price_history) >= 10 else 0.0)

        inventory      = self.book.positions[self.agent_id]
        time_remaining = 1.0 - (self.t / self.episode_length)
        ext_prob       = float(np.clip(self.true_prob + np.random.normal(0, 0.05), 0.0, 1.0))

        return np.array([
            best_bid,
            best_ask,
            np.clip(spread * 10, 0, 1),
            mid_price,
            np.clip(recent_vol * 20, 0, 1),
            imbalance,
            np.clip(inventory / 20.0, -1, 1),
            time_remaining,
            ext_prob,
        ], dtype=np.float32)

    def step(self, action):
        mid = self.book.get_mid_price()

        # Refresh agent quotes each step
        self.book.cancel_agent_orders(self.agent_id)
        self._apply_action(action, mid)

        # Snapshot cash/pos before noise traders fill our orders
        cash_pre = self.book.cash[self.agent_id]
        pos_pre  = self.book.positions[self.agent_id]

        # Noise traders — primary source of fills
        self._simulate_background_trades()

        # Drift true probability (slow random walk)
        self.true_prob = float(np.clip(
            self.true_prob + np.random.normal(0, 0.005), 0.05, 0.95
        ))
        self._seed_background_liquidity()

        self.t += 1
        terminated = self.t >= self.episode_length
        mid_new = self.book.get_mid_price()
        self.price_history.append(mid_new)

        # Settle at episode end
        if terminated:
            self.book.cancel_agent_orders(self.agent_id)
            outcome = np.random.random() < self.true_prob
            self.book.resolve_event(outcome)

        cash_post = self.book.cash[self.agent_id]
        pos_post  = self.book.positions[self.agent_id]

        # Fill PnL: cash received + mark-to-market on any position change
        # Positive when we earn spread; neutral when nothing is filled
        fill_pnl = (cash_post - cash_pre) + (pos_post - pos_pre) * mid_new

        current_value = cash_post + pos_post * mid_new
        self.peak_value = max(self.peak_value, current_value)
        drawdown_step = max(0.0, (self.peak_value - current_value) / max(self.peak_value, 1.0))

        # Avellaneda-Stoikov: inventory risk is proportional to time elapsed.
        # gamma=0 at t=0 (inventory harmless at start),
        # gamma=1 at t=T (must flatten before resolution).
        time_urgency = self.t / self.episode_length
        inventory_penalty = 0.003 * abs(pos_post) * (1.0 + 4.0 * time_urgency)
        drawdown_penalty  = 0.005 * drawdown_step

        reward = fill_pnl - inventory_penalty - drawdown_penalty

        self.episode_pnl.append(current_value - self.initial_cash)

        obs = self._get_obs()
        info = {
            'cash':        cash_post,
            'inventory':   pos_post,
            'mid_price':   mid_new,
            'true_prob':   self.true_prob,
            'pnl':         current_value - self.initial_cash,
            'pnl_history': list(self.episode_pnl),
            'fill_pnl':    fill_pnl,
        }
        return obs, float(reward), terminated, False, info

    def _apply_action(self, action, mid):
        if action == 0:
            self._quote(mid, 0.02, 2.0)
        elif action == 1:
            self._quote(mid, 0.04, 2.0)
        elif action == 2:
            self._quote(mid, 0.08, 2.0)
        elif action == 3:
            self.book.place_limit_order('bid', max(0.01, mid - 0.02), 2.0, self.agent_id)
        elif action == 4:
            self.book.place_limit_order('ask', min(0.99, mid + 0.02), 2.0, self.agent_id)
        elif action == 5:
            pass  # cancel all, no new orders
        elif action == 6:
            self._quote(mid, 0.04, 2.0)

    def _quote(self, mid, half_spread, size):
        self.book.place_limit_order('bid', max(0.01, mid - half_spread / 2), size, self.agent_id)
        self.book.place_limit_order('ask', min(0.99, mid + half_spread / 2), size, self.agent_id)

    def _simulate_background_trades(self):
        # Multiple noise traders each step — ensures agent orders get filled
        n_traders = np.random.poisson(1.5)
        for _ in range(n_traders):
            side = 'buy' if np.random.random() < 0.5 else 'sell'
            size = np.random.uniform(0.2, 1.5)
            self.book.place_market_order(side, size, 'noise_trader')

    def render(self):
        state = self.book.get_state()
        print(f"t={self.t} | bid={state['best_bid']:.3f} ask={state['best_ask']:.3f} "
              f"spread={state['spread']:.3f} | inv={self.book.positions[self.agent_id]:.2f} "
              f"cash={self.book.cash[self.agent_id]:.2f} | true_p={self.true_prob:.3f}")
