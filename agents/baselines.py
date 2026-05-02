import numpy as np


class RandomAgent:
    def act(self, obs) -> int:
        return np.random.randint(0, 7)


class RuleBasedMarketMaker:
    def __init__(self, base_spread=0.04, max_inventory=10):
        self.base_spread = base_spread
        self.max_inventory = max_inventory

    def act(self, obs) -> int:
        # obs indices: [best_bid, best_ask, spread, mid, vol, imbalance, inventory, time, ext_prob]
        inventory_norm = obs[6]  # normalized to [-1, 1]
        inventory = inventory_norm * 20.0  # denormalize

        if abs(inventory) > self.max_inventory:
            return 5  # cancel all

        # skew based on inventory
        if inventory > 5:
            return 4  # ask only — reduce long position
        elif inventory < -5:
            return 3  # bid only — reduce short position
        else:
            return 1  # medium spread quotes
