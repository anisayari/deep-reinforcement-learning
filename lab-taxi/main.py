import argparse

from agent import Agent
from monitor import interact


def make_taxi():
    try:
        import gymnasium as gym
    except ImportError:
        import gym
    registry = gym.envs.registry
    available = getattr(registry, "env_specs", registry)
    for name in ("Taxi-v4", "Taxi-v3", "Taxi-v2"):
        if name in available:
            return gym.make(name)
    raise RuntimeError("No compatible Taxi environment found")


def main():
    parser = argparse.ArgumentParser(description="Run the Taxi lab")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.window <= args.episodes:
        parser.error("Choose a positive window no larger than the episode count")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("Choose a seed from 0 to 4294967295")
    env = make_taxi()
    try:
        agent = Agent()
        averages, best = interact(env, agent, args.episodes, args.window, args.seed, not args.quiet)
        print(f"Completed windows: {len(averages)}. Best average reward: {best}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
