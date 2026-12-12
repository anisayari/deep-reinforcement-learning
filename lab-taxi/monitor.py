import math
from collections import deque
from collections.abc import Mapping
from numbers import Integral


def interact(env, agent, num_episodes=20000, window=100, seed=None, verbose=True):
    """Return full-window reward averages and their maximum.

    A time limit ends the episode for the starter Agent's single done flag.
    If no window is complete, the deque is empty and its maximum is -inf.
    """
    for size in (num_episodes, window):
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
            raise ValueError("num_episodes and window must be positive integers")
    num_episodes, window = int(num_episodes), int(window)
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        seed = int(seed)
        seed_agent = getattr(agent, "seed", None)
        if callable(seed_agent):
            seed_agent(seed)
    avg_rewards = deque(maxlen=num_episodes)
    best_avg_reward = -math.inf
    recent = deque(maxlen=window)
    total = 0.0
    for episode in range(1, num_episodes + 1):
        if episode == 1 and seed is not None:
            if callable(getattr(env, "seed", None)):  # Legacy Gym
                env.seed(seed)
                observation = env.reset()
            else:
                observation = env.reset(seed=seed)
        else:
            observation = env.reset()
        # Gymnasium returns (observation, info) whereas Gym returned the Taxi state.
        if isinstance(observation, tuple) and len(observation) == 2 and isinstance(observation[1], Mapping):
            state = observation[0]
        else:
            state = observation
        reward_sum = 0.0
        while True:
            action = agent.select_action(state)
            transition = env.step(action)
            if len(transition) == 5:
                next_state, reward, terminated, truncated, _ = transition
                done = terminated or truncated
            else:
                next_state, reward, done, _ = transition
            reward_sum += reward
            if not math.isfinite(reward_sum):
                raise ValueError(f"Nonfinite reward in episode {episode}")
            agent.step(state, action, reward, next_state, done)
            state = next_state
            if done:
                break

        if len(recent) == window:
            total -= recent[0]
        recent.append(reward_sum)
        total += reward_sum
        if len(recent) == window:
            avg_rewards.append(total / window)
            best_avg_reward = max(best_avg_reward, avg_rewards[-1])
        if verbose:
            print(f"\rEpisode {episode}/{num_episodes} || Best average reward {best_avg_reward}",
                  end="", flush=True)
        # The course's 9.7 benchmark only applies to a 100-episode average.
        if window == 100 and best_avg_reward >= 9.7:
            if verbose:
                print(f"\nEnvironment solved in {episode} episodes.")
            break
    if verbose:
        print()
    return avg_rewards, best_avg_reward
