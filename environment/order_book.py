import uuid
from collections import defaultdict


class Order:
    def __init__(self, order_id, side, price, size, agent_id):
        self.order_id = order_id
        self.side = side  # 'bid' or 'ask'
        self.price = price
        self.size = size
        self.agent_id = agent_id


class OrderBook:
    def __init__(self, fee_rate=0.001):
        self.fee_rate = fee_rate
        self.bids = []  # list of Order, sorted descending by price
        self.asks = []  # list of Order, sorted ascending by price
        self.orders = {}  # order_id -> Order
        self.positions = defaultdict(float)  # agent_id -> net position (YES contracts)
        self.cash = defaultdict(float)      # agent_id -> cash
        self.trade_history = []

    def place_limit_order(self, side, price, size, agent_id):
        price = max(0.01, min(0.99, price))
        order_id = str(uuid.uuid4())[:8]
        order = Order(order_id, side, price, size, agent_id)
        self.orders[order_id] = order
        if side == 'bid':
            self.bids.append(order)
            self.bids.sort(key=lambda o: -o.price)
        else:
            self.asks.append(order)
            self.asks.sort(key=lambda o: o.price)
        return order_id

    def place_market_order(self, side, size, agent_id):
        fills = []
        remaining = size
        book = self.asks if side == 'buy' else self.bids
        filled_ids = []

        for order in book:
            if remaining <= 0:
                break
            fill_size = min(remaining, order.size)
            fill_price = order.price
            fee = fill_size * fill_price * self.fee_rate

            if side == 'buy':
                self.positions[agent_id] += fill_size
                self.cash[agent_id] -= fill_size * fill_price + fee
                self.positions[order.agent_id] -= fill_size
                self.cash[order.agent_id] += fill_size * fill_price - fee
            else:
                self.positions[agent_id] -= fill_size
                self.cash[agent_id] += fill_size * fill_price - fee
                self.positions[order.agent_id] += fill_size
                self.cash[order.agent_id] -= fill_size * fill_price + fee

            fills.append({'price': fill_price, 'size': fill_size, 'fee': fee})
            self.trade_history.append({'side': side, 'price': fill_price, 'size': fill_size})
            order.size -= fill_size
            remaining -= fill_size
            if order.size <= 0:
                filled_ids.append(order.order_id)

        for oid in filled_ids:
            self.cancel_order(oid)
        return fills

    def cancel_order(self, order_id):
        if order_id not in self.orders:
            return
        order = self.orders.pop(order_id)
        if order.side == 'bid':
            self.bids = [o for o in self.bids if o.order_id != order_id]
        else:
            self.asks = [o for o in self.asks if o.order_id != order_id]

    def cancel_agent_orders(self, agent_id):
        ids = [oid for oid, o in self.orders.items() if o.agent_id == agent_id]
        for oid in ids:
            self.cancel_order(oid)

    def get_best_bid(self):
        return self.bids[0].price if self.bids else 0.1

    def get_best_ask(self):
        return self.asks[0].price if self.asks else 0.9

    def get_mid_price(self):
        return (self.get_best_bid() + self.get_best_ask()) / 2.0

    def get_spread(self):
        return self.get_best_ask() - self.get_best_bid()

    def get_order_imbalance(self):
        bid_vol = sum(o.size for o in self.bids)
        ask_vol = sum(o.size for o in self.asks)
        total = bid_vol + ask_vol
        if total == 0:
            return 0.0
        return (bid_vol - ask_vol) / total

    def resolve_event(self, outcome: bool):
        resolution_price = 1.0 if outcome else 0.0
        for agent_id in set(list(self.positions.keys()) + list(self.cash.keys())):
            self.cash[agent_id] += self.positions[agent_id] * resolution_price
            self.positions[agent_id] = 0.0

    def get_state(self):
        return {
            'best_bid': self.get_best_bid(),
            'best_ask': self.get_best_ask(),
            'mid_price': self.get_mid_price(),
            'spread': self.get_spread(),
            'order_imbalance': self.get_order_imbalance(),
            'bid_count': len(self.bids),
            'ask_count': len(self.asks),
        }
