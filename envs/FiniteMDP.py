from copy import copy
import numpy as np
import gym
from gym.utils import seeding
from gym import spaces as gym_spaces


class MDPInfo:
    """
    This class is used to store the information of the environment.

    """
    def __init__(self, observation_space, action_space, gamma, horizon):
        """
        Constructor.

        Args:
             observation_space ([Box, Discrete]): the state space;
             action_space ([Box, Discrete]): the action space;
             gamma (float): the discount factor;
             horizon (int): the horizon.

        """
        self.observation_space = observation_space
        self.action_space = action_space
        self.gamma = gamma
        self.horizon = horizon

    @property
    def size(self):
        """
        Returns:
            The sum of the number of discrete states and discrete actions. Only
            works for discrete spaces.

        """
        return self.observation_space.size + self.action_space.size

    @property
    def shape(self):
        """
        Returns:
            The concatenation of the shape tuple of the state and action
            spaces.

        """
        return self.observation_space.shape + self.action_space.shape


class FiniteMDP(gym.Env):
    """
    Finite Markov Decision Process.

    """
    def __init__(self, p, rew, mu=None, gamma=.9, horizon=np.inf):
        """
        Constructor.

        Args:
            p (np.ndarray): transition probability matrix;
            rew (np.ndarray): reward matrix;
            mu (np.ndarray, None): initial state probability distribution;
            gamma (float, .9): discount factor;
            horizon (int, np.inf): the horizon.

        """
        assert p.shape == rew.shape
        assert mu is None or p.shape[0] == mu.size

        # Time horizon for game termination
        self._t = 0
        self.horizon = horizon

        # MDP parameters
        self.p = p
        self.r = rew
        self.mu = mu
        self.P = p
        # MDP properties
        observation_space = gym_spaces.Discrete(p.shape[0])
        action_space = gym_spaces.Discrete(p.shape[1])

        self.observation_space = observation_space
        self.action_space = action_space
        horizon = horizon
        gamma = gamma
        self._mdp_info = MDPInfo(observation_space, action_space, gamma, horizon)
        self.seed()
        #super().__init__(mdp_info)

    def get_state(self):
        return self._state

    def get_signature(self):
        sig = {'state': np.copy(self._state), 't': copy(self._t)}
        return sig

    def set_signature(self, sig):
        self._state = np.copy(sig['state'])
        self._t = copy(sig['t'])

    @property
    def state(self):
        return self._state

    def reset(self, state=None):
        self._t = 0

        if state is None:
            if self.mu is not None:
                self._state = np.array(
                    [self.np_random.choice(self.mu.size, p=self.mu)])
            else:
                self._state = np.array([self.np_random.choice(self.p.shape[0])])
        else:
            self._state = state
        return self._state

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        # Increment timestep
        if self._t >= self.horizon:
            return self._state, 0, True, {}

        if np.isscalar(action):
            action = [action]
        p = self.p[self._state[0], action[0], :]
        # if np.sum(p) != 1:
        #     print("ASD")
        next_state = np.array([self.np_random.choice(p.size, p=p)])

        absorbing = not np.any(self.p[next_state[0], :, :])
        reward = self.r[self._state[0], action[0], next_state[0]]
        self._t += 1
        # Signal that the state is terminal, if the time horizon has been reached
        if self._t >= self.horizon:
            absorbing = True

        self._state = next_state

        return self._state, reward, absorbing, {}

    def render(self, mode='human'):
        raise NotImplementedError

    @property
    def info(self):
        """
        Returns:
             An object containing the info of the environment.

        """
        return self._mdp_info

    def bellmap_op(self, V):
        """
        Applies the optimal Bellman operator to a value function V.

        :param V: a value function. Shape: (S,)
        :return: the updated value function and the corresponding greedy action for each state. Shapes: (S,) and (S,)
        """

        assert V.shape == (self.P.shape[0],), "V must be an {0}-dimensional vector".format(self.P.shape[0])
        R = self.r.transpose([1, 0, 2])
        P = self.P.transpose([1, 0, 2])
        R = np.sum(P * R, axis=2)
        gamma = 0.9999
        Q = np.empty((self.P.shape[1], self.P.shape[0]))
        for a in range(self.P.shape[1]):
            Q[a] = R[a] + gamma * P[a].dot(V)

        return Q.argmax(axis=0), Q.max(axis=0), Q

    def value_iteration(self, max_iter=1000, tol=1e-7, verbose=False,qs =False):
        """
        Applies value iteration to this MDP.

        :param max_iter: maximum number of iterations
        :param tol: tolerance required to converge
        :param verbose: whether to print info
        :return: the optimal policy and the optimal value function. Shapes: (S,) and (S,)
        """

        # Initialize the value function to zero
        V = np.zeros(self.P.shape[0],)

        for i in range(max_iter):

            # Apply the optimal Bellman operator to V
            pi, V_new, Q = self.bellmap_op(V)

            # Check whether the difference between the new and old values are below the given tolerance
            diff = np.max(np.abs(V - V_new))
            gamma = 0.9999
            if verbose:
                print("Iter: {0}, ||V_new - V_old||: {1}, ||V_new - V*||: {2}".format(i, diff,
                                                                                      2*diff*gamma/(1-gamma)))

            # Terminate if the change is below tolerance
            if diff <= tol:
                break

            # Set the new value function
            V = V_new
        if qs:
            return pi, V, Q.T
        else:
            return pi, V

    def policy_eval(self, policy, gamma=1.0, theta=0.0001):
        """
        Evaluate a policy given an environment and a full description of the environment's dynamics.

        Args:
            policy: [S, A] shaped matrix representing the policy.
            env: OpenAI env. env.P represents the transition probabilities of the environment.
                env.P[s][a] is a list of transition tuples (prob, next_state, reward, done).
                env.nS is a number of states in the environment.
                env.nA is a number of actions in the environment.
            theta: We stop evaluation once our value function change is less than theta for all states.
            discount_factor: Gamma discount factor.

        Returns:
            Vector of length env.nS representing the value function.
        """
        # Start with a random (all 0) value function
        nS = self.P.shape[0]
        nA = self.P.shape[1]
        V = np.zeros(nS)
        Q = np.zeros((nS, nA))
        while True:
            delta = 0
            # For each state, perform a "full backup"
            for s in range(nS):
                v = 0
                # Look at the possible next actions
                for a, action_prob in enumerate(policy[s]):
                    try:
                        reward = np.dot(self.r[s, a], self.P[s, a])
                    except:
                        reward = self.r[s, a]
                    q = reward
                    # For each action, look at the possible next states...
                    for next_state, prob in enumerate(self.P[s][a]):
                        try:
                            reward = self.r[s, a, next_state]
                        except:
                            reward = self.r[s, a]
                        # done = not np.any(self.p[next_state, :, :]) or np.mean(self.p[next_state, :, next_state]) == 1.
                        v += action_prob * prob * (reward + gamma * V[next_state])
                        q += prob * (reward + gamma * V[next_state])
                    Q[s, a] = q
                # How much our value function changed (across any states)
                delta = max(delta, np.abs(v - V[s]))
                V[s] = v

            # Stop evaluating once our value function change is below a threshold
            if delta < theta:
                break
        return np.array(V), np.array(Q)