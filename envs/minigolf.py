"""classic Linear Quadratic Gaussian Regulator task"""

import gym
import numpy as np
from gym import spaces
from gym.utils import seeding

"""
Minigolf task.

References
----------
  - Penner, A. R. "The physics of putting." Canadian Journal of Physics 80.2 (2002): 83-96.

"""

def generate_minigolf(**game_params):
    if game_params is None:
        game_params = {}
    return MiniGolf(**game_params)


class MiniGolf(gym.Env):
    metadata = {
        'render.modes': ['human', 'rgb_array'],
        'video.frames_per_second': 30
    }

    def __init__(self, horizon=20, gamma=0.99, min_pos=0., max_pos=20., min_action=1e-5, max_action=2.,
                 putter_length=1., hole_size=0.1, sigma_noise=0.3, ball_radius=0.02135):
        self.horizon = horizon
        self.gamma = gamma

        self.min_cum_reward = -100 + -1*horizon
        self.max_cum_reward = 0

        self.min_pos = min_pos
        self.max_pos = max_pos
        self.min_action = np.float32(min_action)
        self.max_action = np.float32(max_action)
        self.putter_length = putter_length # [0.7:1.0]
        self.friction = 0.131 # [0.065:0.196]
        self.hole_size = hole_size # [0.10:0.15]
        self.sigma_noise = sigma_noise
        self.ball_radius = ball_radius
        self.min_variance = 1e-2  # Minimum variance for computing the densities

        # gym attributes
        self.viewer = None
        low = np.array([self.min_pos], dtype=np.float32)
        high = np.array([self.max_pos], dtype=np.float32)

        # self.action_space = spaces.Box(low=self.min_action,
        #                                high=self.max_action,
        #                                shape=(1,))
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=low, high=high)

        # initialize state
        self.seed()
        self.reset()

    def step(self, action, render=False):
        if self._t >= self.horizon or self.done:
            return self.get_state(), 0, True, {}
        action = action * (self.max_action - self.min_action) / 3
        # action = np.clip(action, self.min_action, self.max_action / 2)

        noise = 10
        while abs(noise) > 1:
            noise = self.np_random.randn() * self.sigma_noise
        u = action * self.putter_length * (1 + noise)

        v_min = np.sqrt(10 / 7 * self.friction * 9.81 * self.state)
        v_max = np.sqrt((2*self.hole_size - self.ball_radius)**2*(9.81/(2*self.ball_radius)) + v_min**2)

        deceleration = 5 / 7 * self.friction * 9.81

        t = u / deceleration
        xn = self.state - u * t + 0.5 * deceleration * t ** 2

        reward = 0
        done = True
        if u < v_min:
            reward = -1
            done = False
        elif u > v_max:
            reward = -100

        self.state = xn
        self._t += 1
        self.done = done
        terminal = True if self._t >= self.horizon or done else False
        # TODO the last three values should not be used
        return self.get_state(), float(reward), terminal, {"xn": xn, "action": action}

    #Custom param for transfer

    def getEnvParam(self):
        return np.asarray([np.ravel(self.putter_length), np.ravel(self.friction),
                           np.ravel(self.hole_size), np.ravel(self.sigma_noise**2)])

    def get_signature(self):
        sig = {'state': np.copy(self.state), 't': self._t, 'done':self.done}
        return sig

    def set_signature(self, sig):
        self.state = np.copy(sig['state'])
        self._t = sig['t']
        self.done = sig['done']

    def reset(self, state=None):
        if state is None:
            self.state = np.array([self.np_random.uniform(low=self.min_pos,
                                                          high=self.max_pos)])
        else:
            self.state = np.array(state)
        self._t = 0
        self.done = False
        return self.get_state()

    def get_state(self):
        return np.array(self.state) / self.max_pos

    def get_true_state(self):
        """For testing purposes"""
        return np.array(self.state)

    def clip_state(self, state):
        return state

    def clip_action(self, action):
        return action

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def reward(self, state, action, next_state):

        deceleration = 5 / 7 * self.friction * 9.81

        u = np.sqrt(2 * deceleration * (state - next_state))

        v_min = np.sqrt(10 / 7 * self.friction * 9.81 * state)
        v_max = np.sqrt((2*self.hole_size - self.ball_radius)**2*(9.81/(2*self.ball_radius)) + v_min**2)

        reward = 0
        done = True
        if u < v_min:
            reward = -1
            done = False
        elif u > v_max:
            reward = -100

        return reward, done
