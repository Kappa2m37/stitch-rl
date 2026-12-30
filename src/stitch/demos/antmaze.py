"""AntMaze demonstrations from Minari: 29 simulator numbers per step (15 positions, 14 velocities)."""
import json

import numpy as np

from ..geometry import up_of, yaw_of
from .ant import ant_body
from .format import Episode, assemble


def load(config):
    import minari

    data = minari.load_dataset(config.dataset)
    episodes, observations = [], []
    for raw in data.iterate_episodes():
        qpos, qvel = raw.infos["qpos"], raw.infos["qvel"]
        body = ant_body(qpos, qvel).astype(np.float32)
        episodes.append(Episode(
            actions=raw.actions.astype(np.float32),
            simulator=np.concatenate([qpos, qvel], 1),
            state=body,
            body=body,
            objects={"ant": qpos[:, :2]},
            yaw=yaw_of(qpos[:, 3:7]),
            fallen=up_of(qpos[:, 3:7]) <= 0,
            logged=(raw.observations["observation"][:-1].astype(np.float32),
                    raw.actions.astype(np.float32)),
        ))
        observations.append(np.concatenate(
            [raw.observations["achieved_goal"], raw.observations["observation"]], 1))
    observations = np.concatenate(observations)
    task_info = {
        "observation_mean": observations.mean(0).tolist(),
        "observation_std": (observations.std(0) + 1e-3).tolist(),
        "simulator": json.loads(data.storage.metadata["eval_env_spec"]),
    }
    return assemble(episodes, config, task_info)
