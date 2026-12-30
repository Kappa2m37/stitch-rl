"""Evaluate episodes on a fixed, explicitly supplied seed set."""
def evaluate(agent, env, seeds, max_steps=500):
    episodes = []
    for seed in seeds:
        observation, _ = env.reset(seed=int(seed))
        env.action_space.seed(int(seed))
        total = 0.0
        for length in range(1, max_steps + 1):
            action = agent.act(observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            if terminated or truncated:
                break
        episodes.append({"seed": int(seed), "return": total, "length": length})
    return episodes
