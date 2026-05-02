from stable_baselines3 import PPO, DQN
from stable_baselines3.common.env_util import make_vec_env


def train_agent(env_class, env_kwargs=None, algorithm="PPO", total_timesteps=300_000):
    if env_kwargs is None:
        env_kwargs = {}

    if algorithm == "PPO":
        # 4 parallel environments — diverse experience, faster convergence
        vec_env = make_vec_env(env_class, n_envs=4, env_kwargs=env_kwargs)
        model = PPO(
            "MlpPolicy", vec_env, verbose=1,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs={"net_arch": [256, 256]},  # larger network
        )
    elif algorithm == "DQN":
        # DQN does not support VecEnv — single env
        single_env = env_class(**env_kwargs)
        model = DQN(
            "MlpPolicy", single_env, verbose=1,
            learning_rate=1e-4,
            buffer_size=50_000,
            batch_size=64,
            exploration_fraction=0.2,
            policy_kwargs={"net_arch": [256, 256]},
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    model.learn(total_timesteps=total_timesteps)
    return model


def evaluate_agent(model, env, n_episodes=200):
    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        ep_info = None
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
            ep_info = info
        results.append({
            'episode':         ep,
            'final_pnl':       ep_info.get('pnl', 0.0),
            'pnl_history':     ep_info.get('pnl_history', [0.0]),
            'final_inventory': ep_info.get('inventory', 0.0),
        })
    return results
