import copy
from helpers import stable_normalizer, argmax, max_Q
from rl.make_game import is_atari_game
import numpy as np
from igraph import Graph
import plotly.graph_objects as go
from utils import make_action_sampler, make_rollout_policy
import json
from models.network import AzeroBrain


def sample(env, action, budget):
        env.seed()
        s, r, done, _ = env.step(action)
        budget -= 1
        return s, r, done, budget


class Action(object):
    """ Action object """

    def __init__(self, index, parent_state, ql=False):
        self.index = index
        self.parent_state = parent_state
        self.W = 0.0
        self.M2 = 0.0
        self.n = 0
        self.ql = ql
        self.Q = -np.inf if self.ql else 0
        self.sigma = np.inf
        self.rewards = []
        self.child_state = None

    def add_child_state(self, env, budget,  max_depth=200, depth=0, sampler='uniform', epsilon=0.,
                        rollout_policy='uniform', ql=False, rollout_depth=None, model=None, add_noise=False):
        if rollout_depth is None:
            rollout_depth = max_depth
        s, reward, terminal, budget = sample(env, self.index,  budget)
        self.child_state = State(parent_action=self,
                                 na=self.parent_state.na,
                                 env=env,
                                 root=False,
                                 max_depth=max_depth,
                                 budget=budget,
                                 s=s,
                                 reward=reward,
                                 terminal=terminal,
                                 depth=depth,
                                 sampler=sampler,
                                 epsilon=epsilon,
                                 rollout_policy=rollout_policy,
                                 ql=ql,
                                 rollout_depth=rollout_depth,
                                 model=model,
                                 add_noise=add_noise)

        return self.child_state, self.child_state.remaining_budget

    def update(self, R, ql=False, alpha=0.1, gamma=1., beta=2):

        if ql:
            lr = 1 / (beta + (self.n) ** alpha)
            if self.n == 0:
                self.Q = gamma * self.child_state.V + R
            else:
                no_children = True
                for a in self.child_state.child_actions:
                    no_children = no_children and (a.child_state is None)
                if no_children:
                    opt_future = self.child_state.V
                else:
                    opt_future = np.max([a.Q for a in self.child_state.child_actions])
                self.Q = self.Q + lr * (R + gamma * opt_future - self.Q)
            self.n += 1
        else:
            self.update_aggregate(R)
            self.finalize_aggregate()

    def update_aggregate(self, new_sample):
        self.n += 1
        delta = new_sample - self.Q
        self.Q += delta / self.n
        delta2 = new_sample - self.Q
        self.M2 += delta * delta2

    def finalize_aggregate(self):
        if self.n < 2:
            self.sigma = np.inf
        else:
            self.sigma = self.M2 / self.n


class State(object):
    """ State object """

    def __init__(self, parent_action, na, env, budget,  root=False, max_depth=200, s=None, reward=0, terminal=False,
                 depth=0, sampler='uniform', epsilon=0., rollout_policy='uniform', ql=False, rollout_depth=None,
                 model=None, add_noise=False):

        """ Initialize a new state """
        self.parent_action = parent_action
        # Child actions
        self.na = na
        self.remaining_budget = budget
        self.depth = depth
        self.terminal = self.is_terminal(max_depth, env)
        self.s = s
        self.reward = reward
        self.root = root
        self.n = 0
        self.child_actions = []
        self.epsilon = epsilon
        self.ql = ql
        self.add_noise = add_noise
        if rollout_depth is None:
            rollout_depth = max_depth
        if na != np.inf:
            self.discrete_actions = True
            self.child_actions = [Action(a, parent_state=self, ql=ql) for a in range(na)]
            self.n_children = na
            actions = np.arange(na, dtype=int)
            self.action_sampler = lambda _: np.random.choice(actions)
            last_action = self.parent_action.index if self.parent_action is not None else 0
            self.rollout_policy = make_rollout_policy(rollout_policy, env, last_action=last_action)
        else:
            self.discrete_actions = False
            self.n_children = 0
            self.action_sampler = make_action_sampler(sampler, env, eps=self.epsilon)
            self.rollout_policy = make_action_sampler(sampler, env, eps=0)

        if self.terminal or root or terminal:
            self.V = 0.
        elif model is not None:
            self.V = 0
            _, self.V = model.predict_one(self.s)
        elif env is None:
            print("Warning, no environment was provided, initializing to 0 the value of the state!")
            self.V = 0
        else:
            self.V, self.remaining_budget = self.evaluate(env, budget, rollout_depth, terminal)
        self.env = env

    def is_terminal(self, max_depth, env):
        return self.depth == max_depth

    def to_json(self):
        v = np.sum([action.Q * action.n for action in self.child_actions]) / (np.sum(
                                                                        [action.n for action in self.child_actions]))
        if np.isnan(v):
            v = self.V
        inf = {
            "V": str(v) + '<br>',
            "n": str(self.n) + '<br>',
            "d": str(self.depth) + '<br>'
        }
        if self.parent_action is not None:
            inf["Q"] = str(self.parent_action.Q) + '<br>'
        return json.dumps(inf)

    def sample(self, env, action,  budget):
        s, r, done, budget = sample(env, action, budget)
        self.reward = r
        self.s = s
        return done, budget

    def add_child_action(self, a):
        for action in self.child_actions:
            if a == action.index:
                return action

        child_action = Action(a, parent_state=self, ql=self.ql)
        self.child_actions.append(child_action)
        self.n_children += 1
        return child_action

    def select(self, c=1.5, csi=1., b=1., variance=False, alpha=0.6, beta=1.0, model=None):
        """
         Select one of the child actions based on UCT rule
         :param c: UCB exploration constant
         :param csi: exploration constant
         :param b: parameter such that the rewards belong to [0, b]
         """

        if not self.discrete_actions:
            assert 0 < alpha < 1, "Provide a valid PW exponent"
            k = np.ceil(beta * self.n ** alpha)
            if k >= self.n_children:
                a = self.action_sampler(self.env.get_state(), self.n_children)
                action = self.add_child_action(a)
                return action
        if model is not None:
            P, _ = model.predict_one(self.s)
        else:
            P = np.ones(len(self.child_actions))
        if self.add_noise:
            P = 0.75 * P + 0.25 * np.random.dirichlet([2 for _ in range(len(P))])

        if not variance:
            # uct_upper_bound = np.array(
            #     [child_action.Q + P[i] * c * np.sqrt(np.log(self.n) / (child_action.n)) if child_action.n > 0 else np.inf
            #      for i, child_action in enumerate(self.child_actions)])
            uct_upper_bound = np.array(
                [child_action.Q + P[i] * c * np.sqrt(self.n / (child_action.n + 1)) for i, child_action in
                 enumerate(self.child_actions)])
            winner = argmax(uct_upper_bound)
            return self.child_actions[winner]

        if self.n > 0:
            logp = np.log(self.n)
        else:
            logp = -np.inf

        bound = np.array([child_action.Q + P[i] * (np.sqrt(
            csi * child_action.sigma * logp / child_action.n) + 3 * c * b * csi * logp / child_action.n)
                          if child_action.n > 0 and not np.isinf(child_action.sigma).any() else np.inf
                          for (i, child_action) in enumerate(self.child_actions)])

        winner = argmax(bound)
        return self.child_actions[winner]

    def update(self):
        """ update count on backward pass """
        self.n += 1

    def evaluate(self, env, budget, max_depth=200, terminal=False):
        return_, budget = self.random_rollout(self.rollout_policy, env, budget, max_depth, terminal)
        return return_, budget

    @staticmethod
    def random_rollout(sampler, env, budget, max_depth=200, terminal=False):
        """Rollout from the current state following a random policy up to hitting a terminal state"""
        if terminal:
            return 0, budget

        done = False
        env.seed(np.random.randint(1e7))
        ret = 0
        t = 0
        try:
            s = env.get_state()
        except:
            s = env.state
        while t < max_depth and not done:
            action = sampler(s)
            s, r, done, _ = env.step(action)
            ret += r
            budget -= 1
            t += 1
        return ret, budget


class OL_MCTS(object):
    ''' MCTS object '''
    def __init__(self, root, root_index, na, gamma, model=None, variance=False, depth_based_bias=False,
                 sampler='uniform', alpha=0.6, epsilon=0., rollout_policy='uniform', ql=False, alpha_lr=0.2,
                 beta_lr=1.):
        self.root = root
        self.root_index = root_index
        self.na = na
        self.gamma = gamma
        self.depth_based_bias = depth_based_bias
        self.variance = variance
        self.sampler = sampler
        self.alpha = alpha
        self.epsilon = epsilon
        self.rollout_policy = rollout_policy
        self.ql = ql
        self.alpha_lr = alpha_lr
        self.beta_lr = beta_lr
        self.brain = model

    def create_root(self, env, budget, add_noise=False):
        if self.root is None:
            signature = env.get_signature()
            s = env.get_state()
            self.root_signature = signature
            self.root = State(parent_action=None, na=self.na, env=env, root=True, budget=budget, sampler=self.sampler,
                              epsilon=self.epsilon, rollout_policy=self.rollout_policy, ql=self.ql, s=s,
                              add_noise=True, model=self.brain)
        else:
            raise (NotImplementedError("Need to reset the tree"))

    def get_actions(self):
        return [a.index for a in self.root.child_actions]

    def search(self, n_mcts, c, Env, mcts_env, budget=10000000, max_depth=500, fixed_depth=False, rollout_depth=-1,
               add_noise=False):
        """ Perform the MCTS search from the root """
        mcts_env = copy.deepcopy(Env)
        if n_mcts > 1:
            budget = 10000000
        else:
            n_mcts = 10000000
        if hasattr(mcts_env,  'set_search'):
            mcts_env.set_search()
        root_signature = mcts_env.get_signature()
        self.create_root(mcts_env, budget, add_noise=add_noise)
        if self.root.terminal:
            raise (ValueError("Can't do tree search from a terminal state"))

        is_atari = is_atari_game(mcts_env)
        if is_atari:
            raise NotImplementedError
        it = 0
        while budget > 0 and it < n_mcts:
            state = self.root  # reset to root for new trace
            mcts_env.set_signature(root_signature)
            mcts_env.seed()
            st = 0
            terminal = False
            while not state.terminal:
                bias = c * self.gamma ** st / (1 - self.gamma) if self.depth_based_bias else c
                action = state.select(c=bias, variance=self.variance, alpha=self.alpha, beta=1., model=self.brain)
                st += 1
                if action.child_state is not None:
                    state = action.child_state  # select
                    terminal, budget = state.sample(mcts_env, action.index, budget)
                    if terminal:
                        break
                else:
                    r_depth = max_depth if fixed_depth else max_depth - st
                    if r_depth >= 0:
                        r_depth = max(rollout_depth - st, r_depth)
                        state, budget = action.add_child_state(mcts_env,  budget, max_depth, depth=st,
                                                               sampler=self.sampler, epsilon=self.epsilon,
                                                               rollout_policy=self.rollout_policy,
                                                               ql=self.ql, rollout_depth=r_depth,
                                                               model=self.brain)  # expand
                    else:
                        if rollout_depth > max_depth:
                            if self.brain is not None:
                                _, state.V = self.brain.predict_one(state.s)
                            else:
                                state.V, budget = state.evaluate(mcts_env, budget, rollout_depth-max_depth, terminal)
                    break
            # if st == max_depth:
            #     break
            # Back-up
            it += 1
            R = state.V
            state.update()
            while state.parent_action is not None:  # loop back-up until root is reached
                if not terminal and not self.ql:
                    R = state.reward + self.gamma * R
                else:
                    R = state.reward
                    terminal = False
                action = state.parent_action
                action.update(R, ql=self.ql, alpha=self.alpha_lr, beta=self.beta_lr, gamma=self.gamma)
                state = action.parent_state
                state.update()
            self.last_action = action

    def return_results(self, temp, on_visits=False, greedy=False):
        """ Process the output at the root node """
        counts = np.array([child_action.n for child_action in self.root.child_actions])
        Q = np.array([child_action.Q for child_action in self.root.child_actions])
        if on_visits:
            pi_target = stable_normalizer(counts, temp=1.)
        else:
            pi_target = max_Q(Q)
        if greedy:
            pi = np.zeros(len(pi_target))
            pi[argmax(pi_target)] = 1
            pi_target = pi
        V_target = np.sum(pi_target * Q)[None]
        return self.root_signature, pi_target, V_target

    def forward(self, a, s1, r):
        """ Move the root forward """
        self.root = None
        self.root_index = s1

    def reset(self):
        self.root = None

    def set_brain(self, brain):
        self.brain = brain

    def set_brain_weights(self, weights, args):
        if self.brain is None:
            if args["use_torch"]:
                from models.network_pytorch import AzeroBrain
            else:
                from models.network import AzeroBrain
            self.brain = AzeroBrain(args["obs_dim"], args["act_dim"], args["network_type"])
        self.brain.set_weights(weights.copy())

    def visualize(self):
        g = Graph()
        v_label = []
        a_label = []
        nr_vertices = self.inorderTraversal(self.root, g, 0, 0, v_label, a_label)
        lay = g.layout_reingold_tilford(mode="in", root=[0])
        position = {k: lay[k] for k in range(nr_vertices)}
        Y = [lay[k][1] for k in range(nr_vertices)]
        M = max(Y)
        E = [e.tuple for e in g.es]  # list of edges

        L = len(position)
        Xn = [position[k][0] for k in range(L)]
        Yn = [2 * M - position[k][1] for k in range(L)]
        Xe = []
        Ye = []
        label_xs = []
        label_ys = []
        for edge in E:
            Xe += [position[edge[0]][0], position[edge[1]][0], None]
            Ye += [2 * M - position[edge[0]][1], 2 * M - position[edge[1]][1], None]
            label_xs.append((position[edge[0]][0] + position[edge[1]][0]) / 2)
            label_ys.append((2 * M - position[edge[0]][1] + 2 * M - position[edge[1]][1]) / 2)

        labels = v_label
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Xe,
                                 y=Ye,
                                 mode='lines',
                                 line=dict(color='rgb(210,210,210)', width=1),
                                 hoverinfo='none'
                                 ))
        fig.add_trace(go.Scatter(x=Xn,
                                 y=Yn,
                                 mode='markers',
                                 name='bla',
                                 marker=dict(symbol='circle-dot',
                                             size=5,
                                             color='#6175c1',  # '#DB4551',
                                             line=dict(color='rgb(50,50,50)', width=1)
                                             ),
                                 text=labels,
                                 hoverinfo='text',
                                 opacity=0.8
                                 ))

        axis = dict(showline=False,  # hide axis line, grid, ticklabels and  title
                    zeroline=False,
                    showgrid=False,
                    showticklabels=False,
                    )
        fig.update_layout(title='Tree with Reingold-Tilford Layout',
                          annotations=make_annotations(position, v_label, label_xs, label_ys, a_label, M, position),
                          font_size=12,
                          showlegend=False,
                          xaxis=axis,
                          yaxis=axis,
                          margin=dict(l=40, r=40, b=85, t=100),
                          hovermode='closest',
                          plot_bgcolor='rgb(248,248,248)'
                          )
        fig.show()
        print("A")

    def inorderTraversal(self, root, g, vertex_index, parent_index, v_label, a_label):
        if root:
            g.add_vertex(vertex_index)
            # v_label.append(str(root.index) + " Value="+str(root.V))
            v_label.append(root.to_json())
            if root.parent_action:
                g.add_edge(parent_index, vertex_index)
                a_label.append(str(root.parent_action.index))
            par_index = vertex_index
            vertex_index += 1
            for i, a in enumerate(root.child_actions):
                if hasattr(a, 'child_state'):
                    vertex_index = self.inorderTraversal(a.child_state, g, vertex_index, par_index, v_label,
                                                         a_label)
        return vertex_index

    def print_index(self):
        self.count += 1

    def print_tree(self, root):
        self.print_index()
        for i, a in enumerate(root.child_actions):
            if a.child_state is not None:
                self.print_tree(a.child_state)


def make_annotations(pos, labels, Xe, Ye, a_labels, M, position, font_size=10, font_color='rgb(250,250,250)'):
    L = len(pos)
    if len(labels) != L:
        raise ValueError('The lists pos and text must have the same len')
    annotations = []
    for k in range(L):
        annotations.append(
            dict(
                text=labels[k],  # or replace labels with a different list for the text within the circle
                x=pos[k][0] + 2, y=2 * M - position[k][1],
                xref='x1', yref='y1',
                font=dict(color=font_color, size=font_size),
                showarrow=False)
        )
    for e in range(len(a_labels)):
        annotations.append(
            dict(
                text=a_labels[e],  # or replace labels with a different list for the text within the circle
                x=Xe[e], y=Ye[e],
                xref='x1', yref='y1',
                font=dict(color='rgb(0, 0, 0)', size=font_size),
                showarrow=False)
        )
    return annotations
