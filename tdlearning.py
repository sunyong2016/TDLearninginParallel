'''
Source codes for PyTorch Reinforcement Learning in Rail-Hailing Systems
GOAL: Scaling up Learning with Spatio-Temperal Function Approximation
Author: Yong Sun
Date: 2021-06-15
'''

import math

import torch
from torch.autograd import Variable

from utils_ride_sourcing.db_utils import *
from dbconfig.models import StatesLTDLTable
import numpy as np

class TDLAgent():
    def __init__(self, n_feat, n_state, n_action, lr=0.05):
        self.w, self.b = self.get_gaussian_wb(n_feat, n_state)
        self.n_feat = n_feat
        self.models = []
        self.optimizers = []
        self.criterion = torch.nn.MSELoss()

        for _ in range(n_action):
            model = torch.nn.Linear(n_feat, 1)
            self.models.append(model)
            optimizer = torch.optim.SGD(model.parameters(), lr)
            self.optimizers.append(optimizer)

    def get_gaussian_wb(self, n_feat, n_state, sigma=.2):
        """
        Generate the coefficients of the feature set from Gaussian distribution
        @param n_feat: number of features
        @param n_state: number of states
        @param sigma: kernel parameter
        @return: coefficients of the features
        """
        torch.manual_seed(0)
        w = torch.randn((n_state, n_feat)) * 1.0 / sigma
        b = torch.rand(n_feat) * 2.0 * math.pi
        return w, b

    def get_feature(self, s):
        """
        Generate features based on the input state
        @param s: input state
        @return: features
        """
        features = (2.0 / self.n_feat) ** .5 * torch.cos(
            torch.matmul(torch.tensor(s).float(), self.w) + self.b)
        return features

    def update(self, s, a, y):
        """
        Update the weights for the linear estimator with the given training sample
        @param s: state
        @param a: action
        @param y: target value
        """
        features = Variable(self.get_feature(s))
        y_pred = self.models[a](features)

        loss = self.criterion(y_pred, Variable(torch.Tensor([y])))

        self.optimizers[a].zero_grad()
        loss.backward()
        self.optimizers[a].step()

    def predict(self, s):
        """
        Compute the Q values of the state using the learning model
        @param s: input state
        @return: Q values of the state
        """
        features = self.get_feature(s)
        with torch.no_grad():
            return torch.tensor([model(features) for model in self.models])


    def train(self, date='20161118', lr=0.1, gamma=0.9):
        # n_feature = 100
        # lr = 0.03

        df_drivers = get_driver_info_from_db(date)
        df_states = get_states_info_from_db()
        df_states_geoms = get_states_geom_info_from_db()

        # trajectory = []  # state information
        total_reward_episode = [0]*len(df_drivers)
        n_state = len(df_states)
        # state_size = 2
        # n_action = 1

        counts = np.zeros(n_state)
        values = np.zeros(n_state)
        deltas = np.zeros(n_state)

        # estimator = Estimator(n_feature, state_size, n_action, lr)

        # Traversing Each Driver
        for i_driver in range(len(df_drivers)):
            df_orders = get_orders_by_driver_id(date, df_drivers, i_driver)

            # Orders storing agent trajectory
            for j_order in range(len(df_orders)):
                df_state_current = df_states.query(f'gid == {df_orders.loc[j_order, "id_state_start"]}')  # current order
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

                    q_values_next = self.predict(next_s_feat)
                    td_target = reward + gamma * torch.max(q_values_next)
                    print(q_values_next, td_target)

                    values[cur_state] = td_target.item()
                    deltas[cur_state] = abs((q_values_next-td_target).item())

                    self.update(cur_s_feat, action, td_target)
                    total_reward_episode[i_driver] += reward

                else:
                    # cur_state_td_value = float(df_orders.loc[j_order, 'reward'])
                    continue

        return values, deltas, counts

def training_linear_td_learning_days():
    n_feature = 100
    state_size = 2
    n_action = 1
    lr = 0.1
    estimator = TDLAgent(n_feature, state_size, n_action, lr)

    dates = ['20161121', '20161122', '20161123', '20161124', '20161125', '20161128', '20161129', '20161130']
    for date in dates:
        values, deltas, counts = estimator.train(date=date, lr=0.1, gamma=0.9)
        print(counts)

    return values, deltas


def predict_state_value_for_DB(estimator):
    """
    :param estimator: linear TD estimator for temporal difference learning
    :return:
    """
    df_states = get_states_info_from_db()
    df_states_geoms = get_states_geom_info_from_db()

    n_state = len(df_states)
    values = np.zeros(n_state)
    deltas = np.zeros(n_state)


    sql = ''' update state set "value" = 0, delta = 0;'''
    db.session.execute(sql)
    db.session.commit()

    states = StatesLTDLTable.query.order_by(StatesLTDLTable.gid).all()
    for state in states:
        x_coordinate_state = df_states_geoms.geometry.values[state.gid - 1].centroid.x
        y_coordinate_state = df_states_geoms.geometry.values[state.gid - 1].centroid.y

        cur_s_feat = [x_coordinate_state, y_coordinate_state]
        q_values_next = estimator.predict(cur_s_feat)

        state.value = q_values_next

    db.session.commit()

def put_state_delta_value_into_DB(values, deltas):
    """
    :param estimator: linear TD estimator for temporal difference learning
    :return:
    """
    sql = ''' update state_ltdl set "value" = 0, delta = 0;'''
    db.session.execute(sql)
    db.session.commit()

    states = StatesLTDLTable.query.order_by(StatesLTDLTable.gid).all()
    for state in states:
        state.value = values[state.gid - 1]
        state.delta = deltas[state.gid - 1]

    db.session.commit()


if __name__ == '__main__':
    # estimator, values, deltas = estimator_training_for_spatio_temporal_function(date='20161118', lr=0.1, gamma=0.9)
    values, deltas = training_linear_td_learning_days()
    put_state_delta_value_into_DB(values, deltas)
