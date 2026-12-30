"""Franka Kitchen demonstrations from Minari: 59 observed numbers per step.

Observation layout: joint positions (9), joint velocities (9), object joints (21), their velocities (20).
"""
import numpy as np

from .format import Episode, assemble

STARTED = 0.9  # a subtask has started once its object covered a tenth of the way to its goal


def load(config):
    import minari

    data = minari.load_dataset(config.dataset)
    raw = [(e.observations["observation"], e.actions) for e in data.iterate_episodes()]
    observations = [o[:len(a) + 1] for o, a in raw if len(a) >= config.min_segment]
    actions = [a for _, a in raw if len(a) >= config.min_segment]
    hands = _hand_positions(observations)
    scenes = [np.c_[hand, o[:, 18:39]] for hand, o in zip(hands, observations)]
    joined = np.concatenate(scenes)
    mean, std = joined.mean(0), joined.std(0) + 1e-6
    episodes = [
        Episode(
            actions=a,
            simulator=o,
            state=np.c_[o[:, :9], o[:, 18:39]].astype(np.float32),
            body=o[:, :18],
            objects={"scene": ((scene - mean) / std).astype(np.float32)},
            logged=(o[:len(a)], a),
        )
        for a, o, scene in zip(actions, observations, scenes)
    ]
    everything = np.concatenate(observations)
    task_info = {
        "observation_mean": everything.mean(0).tolist(),
        "observation_std": np.maximum(everything.std(0), 1e-3).tolist(),
        "hand_starts": _hand_starts(observations, hands),
    }
    return assemble(episodes, config, task_info)


def _hand_positions(observations):
    """Position of the gripper in every observation, from the forward kinematics of the simulator."""
    import gymnasium as gym
    import gymnasium_robotics
    import mujoco

    gym.register_envs(gymnasium_robotics)
    env = gym.make("FrankaKitchen-v1", robot_noise_ratio=0.0, object_noise_ratio=0.0).unwrapped
    env.reset(seed=0)
    model, data = env.robot_env.model, env.robot_env.data
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
    result = []
    for episode in observations:
        hands = np.zeros((len(episode), 3))
        for t, row in enumerate(episode):
            data.qpos[:] = np.concatenate([row[:9], row[18:39]])
            mujoco.mj_kinematics(model, data)
            hands[t] = data.site_xpos[site]
        result.append(hands)
    env.close()
    return result


def _hand_starts(observations, hands):
    """Typical hand position at which the demonstrations start to move the object of each subtask."""
    from gymnasium_robotics.envs.franka_kitchen import kitchen_env

    starts = {}
    for name, goal in kitchen_env.OBS_ELEMENT_GOALS.items():
        columns = kitchen_env.OBS_ELEMENT_INDICES[name] + 9  # simulator column -> observation column
        points = []
        for o, hand in zip(observations, hands):
            distance = np.linalg.norm(o[:, columns] - goal, axis=1)
            moved = np.flatnonzero(distance <= STARTED * distance[0])
            if distance.min() < kitchen_env.BONUS_THRESH and len(moved):
                points.append(hand[moved[0]])
        starts[name] = np.median(points, 0).tolist()
    return starts
