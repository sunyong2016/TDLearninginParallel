from typing import Dict, Tuple

import gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from utils_ride_sourcing.db_utils import *


class ReplayBuffer:
    """
    A simple numpy replay buffer.
    """
    def __init__(self, obs_dim: int, size: int, batch_size: int = 32):
        self.obs_buf = np.zeros((size, obs_dim))
        self.acts_buf = np.zeros((size, 1))
        self.rews_buf = np.zeros((size, 1))
        self.next_obs_buf = np.zeros((size, obs_dim))
        self.done_buf = np.zeros((size, 1))
        self.max_size, self.batch_size = size, batch_size
        self.ptr, self.size, = 0, 0

    def store(self,
              obs: np.ndarray,
              act: np.ndarray,
              rew: float,
              next_obs: np.ndarray,
              done: bool,
              ):
        self.obs_buf[self.ptr] = obs
        self.next_obs_buf[self.ptr] = next_obs
        self.acts_buf[self.ptr] = act
        self.rews_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample_batch(self) -> Dict[str, np.ndarray]:
        idxs = np.random.choice(self.size, size=self.batch_size, replace=False)
        return (
            torch.FloatTensor(self.obs_buf[idxs]),
            torch.LongTensor(self.acts_buf[idxs]),
            torch.FloatTensor(self.rews_buf[idxs]),
            torch.FloatTensor(self.next_obs_buf[idxs]),
            torch.FloatTensor(self.done_buf[idxs])
        )


class Network(nn.Module):
    def __init__(self, in_dim, out_dim=1):
        """Initialization."""
        super(Network, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward method implementation."""
        return self.layers(x)


class TDLAgent:
    """TDL Agent interacting with environment."""

    def __init__(
            self,
            # env: gym.Env,
            memory_size: int = 10000,
            epsilon_decay_per_step: float = 1 / 2500,
            target_update: int = 100,
            batch_size: int = 32,
            max_epsilon: float = 1.0,
            min_epsilon: float = 0.1,
            gamma: float = 0.99,
            verbose: bool = False,
            network=None):

        df_states = get_states_info_from_db()
        df_states_geoms = get_states_geom_info_from_db()

        obs_dim = n_state = len(df_states)


        # self.env = env
        self.memory = ReplayBuffer(obs_dim, memory_size, batch_size)
        self.batch_size = batch_size
        self.epsilon = max_epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay_per_step = epsilon_decay_per_step
        self.target_update = target_update
        self.gamma = gamma
        self.verbose = verbose

        # networks: tdl, tdl_target
        self.tdl = Network(obs_dim, out_dim = 1)
        self.tdl_target = Network(obs_dim, out_dim = 1)
        if (network != None):
            self.tdl.load_state_dict(network.state_dict())
        self.tdl_target.load_state_dict(self.tdl.state_dict())
        self.tdl_target.eval()

        # optimizer
        self.optimizer = optim.Adam(self.tdl.parameters())

        # transition to store in memory
        self.transition = list()

        # mode: train / test
        self.is_test = False

        self.update_cnt = 0
        self.step_cnt = 1
        self.scores = []
        self.steps_list = []
        self.score = 0
        self.episode = 0

    def step(self, using_env, action: np.ndarray) -> Tuple[np.ndarray, np.float64, bool]:
        """Take an action and return the response of the env."""
        next_state, reward, done, _ = using_env.step(action)

        if not self.is_test:
            self.transition += [reward, next_state, done]
            self.memory.store(*self.transition)

        return next_state, reward, done

    def train(self, steps: int):
        """Train the agent."""

        self.is_test = False

        for _ in range(steps):
            self.step_cnt += 1
            action = self.select_action(self.state)
            next_state, reward, done = self.step(self.env, action)

            self.state = next_state
            self.score += reward

            # if episode ends
            if done:
                self.episode += 1
                self.state = self.env.reset()
                self.scores.append(self.score)
                self.steps_list.append(self.step_cnt)
                if (self.verbose == True):
                    print("Step:", self.step_cnt, "\t Episode:", self.episode, "\t reward:",
                          self.score, "\t Avg reward:", sum(self.scores) / len(self.scores))
                if (self.episode % 15 == 0 and self.verbose):
                    self._plot()
                self.score = 0

            # if training is ready
            if self.memory.size >= self.batch_size:
                B_states, B_actions, B_rewards, B_next_states, B_dones = self.memory.sample_batch()

                # G_t   = r + gamma * v(s_{t+1})  if B_states != Terminal
                #       = r                       otherwise
                q_vals = self.dqn(B_states)
                curr_q_value = q_vals.gather(1, B_actions)
                next_q_value = self.dqn_target(
                    B_next_states
                ).max(dim=1, keepdim=True)[0].detach()
                mask = 1 - B_dones
                target = (B_rewards + self.gamma * next_q_value * mask)

                # Method 1: Using the MSE between current and target Qs.
                loss = F.mse_loss(target, curr_q_value).mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                self.update_cnt += 1

                # linearly decrease epsilon
                self.epsilon = max(
                    self.min_epsilon, self.epsilon - self.epsilon_decay_per_step)

                # if hard update is needed
                if self.update_cnt % self.target_update == 0:
                    self.dqn_target.load_state_dict(self.dqn.state_dict())
        # self.env.close()

    def estimator_training_for_spatio_temporal_function(estimator, date='20161118', lr=0.1, gamma=0.9):
        # n_feature = 100
        # lr = 0.03

        df_drivers = get_driver_info_from_db(date)
        df_states = get_states_info_from_db()
        df_states_geoms = get_states_geom_info_from_db()

        # trajectory = []  # state information
        total_reward_episode = [0] * len(df_drivers)
        n_state = len(df_states)
        # state_size = 2
        # n_action = 1

        counts = np.zeros(n_state)
        values = np.zeros(n_state)
        deltas = np.zeros(n_state)

        # estimator = Estimator(n_feature, state_size, n_action)

        # Traversing Each Driver
        for i_driver in range(len(df_drivers)):
            df_orders = get_orders_by_driver_id(date, df_drivers, i_driver)

            # Orders storing agent trajectory
            for j_order in range(len(df_orders)):
                df_state_current = df_states.query(
                    f'gid == {df_orders.loc[j_order, "id_state_start"]}')  # current order
                cur_state = df_state_current.index[0] - 1
                counts[cur_state] += 1

                x_coordinate_state = df_states_geoms.geometry.values[cur_state].centroid.x
                y_coordinate_state = df_states_geoms.geometry.values[cur_state].centroid.y

                cur_s_feat = [x_coordinate_state, y_coordinate_state]
                reward = float(df_orders.loc[j_order, 'reward'])
                action = 0

                if j_order != len(df_orders) - 1:  # not last order
                    df_state_next = df_states.query(f'gid == {df_orders.loc[j_order + 1, "id_state_start"]}')  # 当前订单状态
                    next_state = df_state_next.index[0] - 1

                    x_coordinate_ne_state = df_states_geoms.geometry.values[next_state].centroid.x
                    y_coordinate_ne_state = df_states_geoms.geometry.values[next_state].centroid.y

                    next_s_feat = [x_coordinate_ne_state, y_coordinate_ne_state]

                    q_values_next = estimator.predict(next_s_feat)
                    td_target = reward + gamma * torch.max(q_values_next)
                    # print(q_values_next-td_target)

                    values[cur_state] = td_target.item()
                    deltas[cur_state] = abs((q_values_next - td_target).item())

                    estimator.update(cur_s_feat, action, td_target)
                    total_reward_episode[i_driver] += reward

                else:
                    # cur_state_td_value = float(df_orders.loc[j_order, 'reward'])
                    continue

        return values, deltas, counts

    def _plot(self):
        plt.figure(figsize=[12, 9])
        plt.subplot(1, 1, 1)
        plt.title("scores")
        plt.xlabel('Steps:')
        plt.ylabel('Total Reward for episode:')
        plt.plot(self.steps_list, self.scores)
        plt.grid()

        # plt.show()
        plt.savefig('plots/dqn-simple.png')
        plt.close()


if __name__ == "__main__":
    # environment
    env = gym.make("Acrobot-v1")

    agent = TDLAgent(env, verbose=True)

    for i in range(100000):
        agent.train(20)

    ### Testing agent ###
    agent.is_test = True

    state = env.reset()
    done = False
    score = 0

    while not done:
        env.render()
        action = agent.select_action(state)
        next_state, reward, done = agent.step(action)

        state = next_state
        score += reward

    print("score: ", score)
    env.close()
