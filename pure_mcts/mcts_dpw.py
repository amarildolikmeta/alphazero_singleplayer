import numpy as np
import copy
from helpers import (is_atari_game, copy_atari_state, restore_atari_state, stable_normalizer, max_Q, argmax)
from pure_mcts.keyset import KeySet
from pure_mcts.mcts import MCTS, Action, State
from utils import make_action_sampler, make_rollout_policy

DESTROY = False


class StochasticAction(Action):
    """ StochasticAction object """

    def __init__(self, index, parent_state, Q_init=0.0):
        super(StochasticAction, self).__init__(index, parent_state, Q_init)
        self.child_states = []
        self.n_children = 0
        self.state_indices = {}

    def add_child_state(self, s1, r, terminal, signature, budget, env=None, max_depth=200, sampler='uniform',
                        epsilon=0., rollout_policy='uniform', model=None, add_noise=False):
        child_state = StochasticState(s1, r, terminal, self, self.parent_state.na, signature, budget, env=env,
                                      max_depth=max_depth, sampler=sampler, epsilon=epsilon,
                                      rollout_policy=rollout_policy, model=model, add_noise=add_noise)
        self.child_states.append(child_state)

        sk = KeySet(s1)

        # s1_hash = s1.tostring()
        # self.state_indeces[sk.__hash__()] = self.n_children
        self.state_indices[sk] = self.n_children
        self.n_children += 1
        return child_state, child_state.remaining_budget

    def get_state_ind(self, s1):
        # s1_hash = s1.tostring()
        sk = KeySet(s1)
        try:
            #index = self.state_indeces[sk.__hash__()]
            index = self.state_indices[sk]
            return index
        except KeyError:
            return -1

    def sample_state(self):
        p = []
        for i, s in enumerate(self.child_states):
            s = self.child_states[i]
            p.append(s.n / self.n)
        return self.child_states[np.random.choice(a=self.n_children, p=p)]


class StochasticState(State):
    """ StochasticState object """

    def __init__(self, index, r, terminal, parent_action, na, signature, budget, env, max_depth=200, sampler='uniform',
                 epsilon=0., rollout_policy='uniform', model=None, add_noise=None):
        self.parent_action = None
        if na != np.inf:
            actions = np.arange(na, dtype=int)
            self.action_sampler = lambda _: np.random.choice(actions)
            last_action = self.parent_action.index if self.parent_action is not None else 0
            self.rollout_policy = make_rollout_policy(rollout_policy, env, last_action=last_action)
        else:
            self.action_sampler = make_action_sampler(sampler, env, eps=epsilon)
            self.rollout_policy = make_action_sampler(sampler, env, eps=0)
        super().__init__(index, r, terminal, parent_action, na, budget, env=env, max_depth=max_depth, model=model,
                         add_noise=add_noise)
        self.signature = signature
        # self.priors = model.predict_pi(index).flatten()
        self.child_actions = []
        if na != np.inf:
            self.discrete_actions = True
            self.child_actions = [StochasticAction(a, parent_state=self, Q_init=self.V) for a in range(na)]
            self.n_children = na
        else:
            self.discrete_actions = False
            self.n_children = 0

    def select(self, c=1.5, alpha=0.6, beta=1.):
        if not self.discrete_actions:
            assert 0 < alpha < 1, "Provide a valid PW exponent"
            k = np.ceil(beta * self.n ** alpha)
            if k >= self.n_children:
                a = self.action_sampler(self.index, self.n_children)
                action = self.add_child_action(a)
                return action
        """ Select one of the child actions based on UCT rule """
        # TODO check here
        if self.P is not None:
            P = self.P
        else:
            P = np.ones(len(self.child_actions))

        # UCT = np.array(
        #     [child_action.Q + P[i] * c * np.sqrt(np.log(self.n) / (child_action.n)) if child_action.n > 0 else np.inf
        #      for i, child_action in enumerate(self.child_actions)])
        UCT = np.array(
            [child_action.Q + P[i] * c * np.sqrt(self.n / (child_action.n + 1)) for i, child_action in
             enumerate(self.child_actions)])
        winner = argmax(UCT)
        return self.child_actions[winner]

    def add_child_action(self, a):
        for action in self.child_actions:
            if a == action.index:
                return action

        child_action = StochasticAction(a, parent_state=self, Q_init=self.V)
        self.child_actions.append(child_action)
        self.n_children += 1
        return child_action

    def evaluate(self, env, budget, max_depth=200, terminal=False):
        return_, budget = self.random_rollout(self.rollout_policy, env, budget, max_depth, terminal)
        return return_, budget

    def random_rollout(self, sampler, env, budget, max_depth=200, terminal=False):
        """Rollout from the current state following a random policy up to hitting a terminal state"""
        if terminal:
            return 0, budget

        done = False
        env.seed(np.random.randint(1e7))
        ret = 0
        t = 0
        s = self.index
        while t < max_depth and not done:
            action = sampler(s)
            s, r, done, _ = env.step(action)
            ret += r
            budget -= 1
            t += 1
        return ret, budget


class MCTSStochastic(MCTS):
    """ MCTS object """

    def __init__(self, root, root_index, na, gamma, alpha=0.6, model=None, depth_based_bias=False, beta=1,
                 sampler="uniform", epsilon=0., rollout_policy='uniform'):
        super(MCTSStochastic, self).__init__(root, root_index, na, gamma, depth_based_bias=depth_based_bias)
        self.alpha = alpha
        self.beta = beta
        self.sampler = sampler
        self.epsilon = epsilon
        self.rollout_policy = rollout_policy

    def search(self, n_mcts, c, Env, mcts_env, budget=1000000, max_depth=500, rollout_depth=-1, add_noise=False):
        ''' Perform the MCTS search from the root '''
        is_atari = is_atari_game(Env)
        if is_atari:
            snapshot = copy_atari_state(Env)  # for Atari: snapshot the root at the beginning
        else:
            mcts_env = copy.deepcopy(Env)  # copy original Env to rollout from
        if n_mcts > 1:
            budget = 10000000
        else:
            n_mcts = 10000000

        # Check that the environment has been copied correctly

        try:
            sig1 = mcts_env.get_signature()
            sig2 = Env.get_signature()
            if sig1.keys() != sig2.keys():
                raise AssertionError
            if not all(np.array_equal(sig1[key], sig2[key]) for key in sig1):
                raise AssertionError
        except AssertionError:
            print("Something wrong while copying the environment")
            sig1 = mcts_env.get_signature()
            sig2 = Env.get_signature()
            print(sig1.keys(), sig2.keys())
            exit()
        if hasattr(mcts_env, 'set_search'):
            mcts_env.set_search()
        self.root_signature = root_signature = mcts_env.get_signature()
        if self.root is None:
            # initialize new root
            self.root = StochasticState(self.root_index, r=0.0, terminal=False, parent_action=None, na=self.na,
                                        signature=mcts_env.get_signature(), env=mcts_env, budget=budget,
                                        sampler=self.sampler, epsilon=self.epsilon, model= self.brain,
                                        rollout_policy=self.rollout_policy, add_noise=True)
        else:

            self.root.parent_action = None  # continue from current root
        if self.root.terminal:
            raise (ValueError("Can't do tree search from a terminal state"))
        it = 0
        while budget > 0 and it < n_mcts:
            state = self.root  # reset to root for new trace
            mcts_env.set_signature(root_signature)
            mcts_env.seed()
            st = 0
            while not state.terminal:
                bias = c * self.gamma ** st / (1 - self.gamma) if self.depth_based_bias else c
                action = state.select(c=bias, alpha=self.alpha, beta=self.beta)
                st += 1
                k = np.ceil(self.beta * action.n ** self.alpha)
                if k >= action.n_children:
                    s1, r, t, _ = mcts_env.step(action.index)
                    # if action.index == 0 and not np.array_equal(s1.flatten(), action.parent_state.index.flatten()):
                    #     print("WTF")
                    budget -= 1
                    if action.get_state_ind(s1) != -1:
                        state = action.child_states[action.get_state_ind(s1)]  # select
                        state.r = r
                    else:
                        rollout_depth = max_depth - st
                        if rollout_depth >= 0:
                            state, budget = action.add_child_state(s1, r, t, mcts_env.get_signature(), budget,
                                                                   env=mcts_env, max_depth=max_depth - st,
                                                                   sampler=self.sampler, epsilon=self.epsilon,
                                                                   rollout_policy=self.rollout_policy,
                                                                   model=self.brain, add_noise=add_noise)
                        break
                else:
                    state = action.sample_state()
                    mcts_env.set_signature(state.signature)
                    if state.terminal:
                        budget -= 1

            # Back-up
            it += 1
            R = state.V
            state.update()
            while state.parent_action is not None:  # loop back-up until root is reached
                if not state.terminal:
                    R = state.r + self.gamma * R
                else:
                    R = state.r
                action = state.parent_action
                action.update(R)
                state = action.parent_state
                state.update()

    def return_results(self, temp, on_visits=False, greedy=False):
        ''' Process the output at the root node '''
        counts = np.array([child_action.n for child_action in self.root.child_actions])
        actions = self.get_actions()
        Q = np.array([child_action.Q for child_action in self.root.child_actions])
        if on_visits:
            pi_target = stable_normalizer(counts, temp)
        else:
            pi_target = max_Q(Q)
        if greedy:
            pi = np.zeros(len(pi_target))
            pi[argmax(pi_target)] = 1
            pi_target = pi
        V_target = np.sum(pi_target * Q)[None]
        return self.root_signature, pi_target, V_target

    def forward(self, a, s1, r):
        ''' Move the root forward '''
        for action in self.root.child_actions:
            if action.index == a:
                break
        # action = self.root.child_actions[a]
        if not DESTROY and action.n_children > 0:
            if action.get_state_ind(s1) == -1:
                self.root = None
            else:
                self.root = action.child_states[action.get_state_ind(s1)]
                self.root.add_noise = True
                self.root.parent_action = None
                self.root.r = r
        else:
            self.root = None
        self.root_index = s1


    def inorderTraversal(self, root, g, vertex_index, parent_index, v_label, a_label):
        if root:
            g.add_vertex(vertex_index)
            # v_label.append(str(root.index))
            v_label.append(root.to_json())
            if root.parent_action:
                g.add_edge(parent_index, vertex_index)
                a_label.append(str(root.parent_action.index) + "(" + str(root.parent_action.n) + ")")
            par_index = vertex_index
            vertex_index += 1
            for i, a in enumerate(root.child_actions):
                for s in a.child_states:
                    vertex_index = self.inorderTraversal(s, g, vertex_index, par_index, v_label, a_label)
        return vertex_index

    def print_index(self):
        print(self.count)
        self.count += 1

    def print_tree(self, root):
        self.print_index()
        for i, a in enumerate(root.child_actions):
            if hasattr(a, 'child_state'):
                self.print_tree(a.child_state)
