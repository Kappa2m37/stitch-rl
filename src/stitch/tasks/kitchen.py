"""Franka Kitchen: bring several objects to their goals. The goals never change, so there is no hindsight."""
import gymnasium as gym
import numpy as np

from .base import Step, Transition, discount_of


class Task:
    cases = ("all_subtasks",)

    def __init__(self, config, library, training):
        import gymnasium_robotics
        import mujoco
        from gymnasium_robotics.envs.franka_kitchen import kitchen_env

        if config.rl.hindsight:
            raise ValueError("Franka Kitchen has no other goals to learn from: use rl.hindsight=0")
        gym.register_envs(gymnasium_robotics)
        task, info = config.task, library.task_info
        # Episodes always last `episode_steps`; ending them early would punish finishing all subtasks.
        self.env = gym.make("FrankaKitchen-v1", tasks_to_complete=task.subtasks,
                            terminate_on_tasks_completed=False, max_episode_steps=task.episode_steps,
                            robot_noise_ratio=task.robot_noise, object_noise_ratio=task.object_noise)
        self.config, self.skills, self.training = config, library.actions, training
        self.mean = np.array(info["observation_mean"], np.float32)
        self.std = np.array(info["observation_std"], np.float32)
        self.observation_size = len(self.mean) + len(task.subtasks)
        # Per subtask: joints of its object, their goal, and where the hand has to go first.
        self.subtasks = {name: (kitchen_env.OBS_ELEMENT_INDICES[name], kitchen_env.OBS_ELEMENT_GOALS[name],
                                np.array(info["hand_starts"][name])) for name in task.subtasks}
        self.mujoco, robot = mujoco, self.env.unwrapped.robot_env
        self.model, self.data = robot.model, robot.data
        self.hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "end_effector")
        self.seed = config.rl.seed

    def reset(self, rng):
        """The start noise comes from the simulator's own random stream, so `rng` is not used."""
        seed, self.seed = self.seed, None  # only the first reset is seeded
        return self._start(seed)

    def start(self, case, index):
        return self._start(self.config.evaluation.seed + index)

    def _start(self, seed):
        self.raw, _ = self.env.reset(seed=seed)
        self.finished = set()
        return self._observe()

    @property
    def success(self):
        return len(self.finished) == len(self.subtasks)

    def step(self, skill):
        observation, before = self._observe(), self._potential()
        reward, length = 0.0, 0
        for action in self.skills[skill]:
            self.raw, value, terminated, truncated, info = self.env.step(action)
            reward, length = reward + float(value), length + 1
            self.finished.update(info["step_task_completions"])
            if terminated or truncated:
                break
        discount = discount_of(self.config.rl, length)
        reward += discount * self._potential() - before
        transition = Transition(observation, skill, reward, self._observe(),
                                0.0 if terminated else discount)
        return Step(transition, terminated or truncated, length)

    def hindsight(self, rng):
        return ()

    def _potential(self):
        """Minus the distances that are left in the unfinished subtasks (training only)."""
        unfinished = [self.subtasks[name] for name in self.subtasks if name not in self.finished]
        if not (self.training and unfinished):
            return 0.0
        self.mujoco.mj_forward(self.model, self.data)  # brings the position of the hand up to date
        objects = sum(np.linalg.norm(self.data.qpos[joints] - goal) for joints, goal, _ in unfinished)
        hand = min(np.linalg.norm(self.data.site_xpos[self.hand] - start) for _, _, start in unfinished)
        return -self.config.task.shaping_weight * float(objects + self.config.task.hand_weight * hand)

    def _observe(self):
        """The 59 numbers of the simulator, standardised, and one flag per finished subtask."""
        observation = self.raw["observation"].astype(np.float32)
        return np.concatenate([np.clip((observation - self.mean) / self.std, -10, 10),
                               np.array([name in self.finished for name in self.subtasks], np.float32)])

    def progress(self):
        return {}

    def score(self, rates):
        return rates["all_subtasks"]
