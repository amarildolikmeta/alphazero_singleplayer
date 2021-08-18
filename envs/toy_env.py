import numpy as np
from envs.FiniteMDP import FiniteMDP


def generate_toy(**game_params):
    if game_params is None:
        game_params = {}
    return ToyEnv(**game_params)


class ToyEnv(FiniteMDP):
    def __init__(self, scale_reward=False, gamma=0.99, horizon=2):
        self.horizon = horizon
        nA = 2
        nS = 11
        # nS = 7
        p = compute_probabilities(nS, nA)
        r = compute_rewards(nS, nA)
        if scale_reward:
            r /= np.max(r)
        mu = compute_mu(nS)
        super().__init__(p, r, mu, gamma, horizon)


def compute_probabilities(nS, nA):
    p = np.zeros((nS, nA, nS))
    p[0, 0, 1] = 1
    p[0, 1, 2] = p[0, 1, 3] = 0.5
    p[1, 1, 4] = p[1, 0, 4] = 1
    p[2, 0, 5] = p[2, 1, 6] = 1
    p[3, 0, 6] = p[3, 1, 5] = 1
    p[4, 0, 7] = p[4, 1, 8] = 0.4
    p[4, 0, 8] = p[4, 1, 7] = 0.6
    # p[5, 0, 5] = p[5, 1, 5] = 1.
    # p[4, 0, 4] = p[4, 1, 4] = 1.
    # p[6, 0, 6] = p[6, 1, 6] = 1.
    p[5, 0, 9] = p[5, 1, 10] = 0.7
    p[5, 0, 10] = p[5, 1, 9] = 0.3
    p[6, 0, 9] = p[6, 1, 10] = 1
    p[9, 0, 9] = p[9, 1, 9] = p[10, 0, 10] = p[10, 1, 10] = 1
    p[7, 0, 7] = p[7, 1, 7] = p[8, 0, 8] = p[8, 1, 8] = 1
    return p


def compute_rewards(nS, nA):
    r = np.zeros((nS, nA, nS))
    r[1, 0, 4] = r[1, 1, 4] = 0.5
    r[2, 0, 5] = r[3, 1, 5] = 0
    r[3, 0, 6] = r[2, 1, 6] = 0.8
    r[4, 0, 8] = r[4, 1, 7] = 0.4
    r[4, 0, 7] = r[4, 1, 8] = 0.6
    r[5, 0, 9] = 1.
    r[5, 0, 10] = 0.0
    r[5, 1, 10] = 0.9
    r[5, 1, 9] = 0.3
    r[6, 0, 9] = 0.5
    r[6, 1, 10] = 0.4
    return r


def compute_mu(nS):
    mu = np.zeros(nS)
    mu[0] = 1.
    return mu


class PolicyWithValue:
    def __init__(self, P=None, V=None, env=None, random=False):
        if P is None:
            # P = np.array([[0., 1.],
            #               [0.5, 0.5],
            #               [0., 1.],
            #               [1., 0],
            #               [0.5, 0.5],
            #               [0., 1.],
            #               [1., 0.],
            #               [0.5, 0.5],
            #               [0.5, 0.5],
            #               [0.5, 0.5],
            #               [0.5, 0.5]])
            # P = np.array([[0., 1.],
            #               [0.5, 0.5],
            #               [0., 1.],
            #               [1., 0],
            #               [0.5, 0.5],
            #               [0., 1.],
            #               [1., 0.]])
            if random:
                P = np.zeros((env.P.shape[0], env.P.shape[1]))
                for s in range(P.shape[0]):
                    P[:] = 1 / P.shape[1]
                V, Q = env.policy_eval(P)
            else:
                p, v, q = env.value_iteration(max_iter=10000, qs=True)
                P = np.zeros(q.shape)
                for s in range(P.shape[0]):
                    optimals = np.argwhere(q[s] == np.max(q[s]))
                    pi_ = 1. / len(optimals)
                    for a in optimals:
                        P[s, a] = pi_
                V = np.array(v)
        else:
            V, Q = env.policy_eval(P)
        self.P = P
        self.V = V

    def predict(self, x):
        P = []
        V = []
        for i in range(x.shape[0]):
            P.append(self.P[x[i]])
            V.append(self.V[x])
        P = np.array(P)
        V = np.array(V)
        return P, V

    def predict_one(self, x):
        P, v = self.P[x], self.V[x]
        return P[0], v[0]

    def set_weights(self, weights):
        P, v = weights
        self.P = np.copy(P)
        self.V = np.copy(v)

    def get_weights(self):
        return (self.P, self.V)


if __name__ == '__main__':
    mdp = ToyEnv()
    pi = PolicyWithValue()
    gamma = 1.
    num_episodes = 1000
    rets = []
    for i in range(num_episodes):
        ret = 0
        t = 0
        done = False
        s = mdp.reset()
        while not done:
            P, _ = pi.predict_one(s)
            a = np.random.choice(len(P), p=P)
            s, r, done, _ = mdp.step(a)
            ret += r
            t += 1
        rets.append(ret)
    print("Return = %.2f +/- %.2f" %(np.mean(rets), np.std(rets) / np.sqrt(num_episodes)))
    print("Max Return:", np.max(rets))
    print("Returns:")
    print(rets)

