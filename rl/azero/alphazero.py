"""
This is based on alphaZero and has HER feature
"""

import numpy as np
from rl.azero.azero_memory import AzeroMemory
from rl.azero.parallel_sampler import ParallelSampler
from utils import run_episodes, run_random_policy
from time import time
from os import environ
from multiprocess import Pool, set_start_method, get_context
from contextlib import closing

#TODO: prova anche ad usare la search di Azero invece che solo la politica
#TODO: implementa uno scheduler per l'uso di HER. Prova con un decadimento lineare all'inizio e vedi cosa succede. Probabilità di usare her o no per lo specifico episodio
#TODO: cambia la funzione di training


class Azero:
    def __init__(self, env_maker, tree_maker, args, sampler=None):
        """
        Parameters
        ----------
        env_maker : Function with no parameters that returns an instance of the environment
        args : Parameter dictionary used for the enviornment, approximators and tree-search

        """
        np.random.seed(args["random_seed"])
        self.args = args
        self.env_maker = env_maker
        self.env = env_maker()
        state = self.env.reset()
        self.obs_dim = obs_dim = state.shape
        self.act_dim = act_dim = self.env.action_space.n
        self.random_seed = args["random_seed"]
        # Add info to args. Needed in alphazeroTree->set_brain_weights()
        self.args["obs_dim"] = self.obs_dim
        self.args["act_dim"] = self.act_dim
        self.args["HER_prob"] = 1
        self.n_processes = args["max_processes"]
        self.sample_size = args["sample_size"]
        self.test_size = args["test_size"]
        self.batch_size = args["batch_size"]
        self.n_batches = args["n_batches"]
        if args['use_torch']:
            from models.network_pytorch import AzeroBrain as torch_brain
            AzeroBrain = torch_brain
        else:
            from models.network import AzeroBrain as tf_brain
            AzeroBrain = tf_brain
        self.infos = {"epoch": 0,
                      "t-expanded": 0.,
                      "t-training": 0.,
                      "t-pitting": 0.,
                      "ELO": 1000.,
                      "MCTS_ELO": 1000.,
                      "POLICY_ELO": 1000.,
                      "HER_prob": self.args["HER_prob"]}
        self.history = {}  # Training log
        self.memory = AzeroMemory(max_capacity=args["mem_max_capacity"], combined_q=True,
                                  fraction_new_experiences=args['fraction_new_experiences'])
        self.best_elo = -np.inf
        self.tree = None
        self.tree_maker = tree_maker
        self.best_return = -np.inf
        self.sampler = None
        if self.n_processes > 1:
            sampler_params = dict(
                n_workers=self.n_processes,
                seed=args['random_seed'] + 5000,
            )
            self.sampler = ParallelSampler(make_env=env_maker,
                                           make_tree=tree_maker,
                                           args=args,
                                           **sampler_params)

        self.current_brain = AzeroBrain(obs_dim, act_dim, args["network_type"], args["lr"],
                                        pv_loss_ratio=args["pv_loss_ratio"], use_gpu=not args['no_gpu'])
        self.best_weights = self.current_brain.get_weights().copy()

    def learn(self, callbacks=None):
        # set_start_method('spawn', force=True)
        epochs = self.args["n_epochs"]
        if self.args["init_episodes"] > 0:
            self.initialize_memory(self.args["init_episodes"])

        # Initialize callbacks
        if callbacks is not None:
            if isinstance(callbacks, list):
                for callback in callbacks:
                    callback.init_callback(self)
            else:
                callbacks.init_callback(self)

        for epoch in range(epochs):
            print("Epoch:", epoch)
            self.infos["epoch"] = epoch
            # Set training epochs adequately
            if epoch <= 3:
                training_epochs = 5
            elif 5 >= epoch > 3:
                training_epochs = 2
            else:
                training_epochs = 1

            # Simulate games to increase experiences
            t0 = time()
            self.expand_memory()
            self.infos["t-expanded"] = time() - t0
            # Infer memory size to evaluate delta_expand
            if epoch == 0:
                """
                        Test the untrained model
                """

                # Run callbacks every time-step
                if callbacks is not None:
                    if isinstance(callbacks, list):
                        for i, callback in enumerate(callbacks):
                            callback.on_step()
                    else:
                        callbacks.on_step()
                self.infos["epoch"] = epoch
            else:
                """
                    Train the model and then test it
                """
                t0 = time()
                self.history = self.train_model(epochs=training_epochs)
                self.infos["t-training"] = time() - t0
                self.infos["memory size"] = len(self.memory.samples)

                # Run callbacks every time-step
                if callbacks is not None:
                    if isinstance(callbacks, list):
                        for i, callback in enumerate(callbacks):
                            callback.on_step()
                    else:
                        callbacks.on_step()
                self.infos["epoch"] = epoch
            if self.args["enable_pitting"]:
                if epoch % self.args["frequency_test"] == 0 and epoch != 0:
                    if self.infos["return"] > self.best_return:
                        '''
                                                Update if current model is better than old one
                                                (self.infos["return"] is updated by test_callback)

                                                best_model: it is used to populate the memory
                                                current_model: it is the new trained policy

                                                Update the best_model with the current_model if the latter achieve better performances
                                                otherwise discard the current_model and start again
                                                '''
                        # print("Updated on epoch {}".format(epoch))
                        self.best_return = self.infos["return"]
                        self.best_weights = self.current_brain.get_weights()
                        self.current_brain.save("{}best_model.h5".format(self.args["path_results"]))
                    else:
                        self.current_brain.set_weights(self.best_weights)
            else:
                # Always update
                self.best_weights = self.current_brain.get_weights()
                self.current_brain.save("{}best_model.h5".format(self.args["path_results"]))
        if self.sampler is not None:
            self.sampler.close()

    def initialize_memory(self, initial_episodes=100):

        if self.args["HER"] != "Posterior":
            self.expand_memory(initial_episodes)
        else:
            if self.n_processes == 1:
                experiences = run_random_policy(self.env_maker, np.random.randint(100000000),
                                                (self.args["gamma"], self.args["k"]), initial_episodes, env=self.env)
            else:
                iterations = max(initial_episodes // self.n_processes, 1)
                remainder = initial_episodes % self.n_processes if self.n_processes < initial_episodes else 0
                episodes = [iterations for _ in range(self.n_processes)]
                for i in range(remainder):
                    episodes[i] += 1
                with closing(Pool(self.n_processes)) as pool:
                    envs = [self.env_maker for _ in range(self.n_processes)]
                    seeds = np.random.randint(100000000, size=self.n_processes)
                    arg = [(self.args["gamma"], self.args["k"]) for _ in range(self.n_processes)]

                    # Pool does not accept multiple arguments. You need to zip them
                    results = pool.starmap(run_random_policy, zip(envs, seeds, arg, episodes))
                    pool.close()
                    pool.join()
                experiences = [item for sublist in results for item in sublist]
            self.memory.add_batch(experiences)
        self.train_model(epochs=5)

    def expand_memory(self, episodes=-1):
        """
        Memory is expanded using best_weights
        """

        # NOTE: puoi picklare più file alla volta...

        weights_to_use = self.current_brain.get_weights()

        # Only known method to avoid memory allocation on gpu
        environ['CUDA_VISIBLE_DEVICES'] = '-1'
        if episodes == -1:
            episodes = self.sample_size
        if self.n_processes == 1:
            env = self.env
            if self.tree is None:
                self.tree = self.tree_maker(env)
                self.tree.set_brain(self.current_brain)
            tree = self.tree
            experiences = run_episodes(self.tree_maker, self.env_maker, weights_to_use,
                                       np.random.randint(1000000), n_episodes=episodes, tree=tree,
                                       HER_prob=self.args["HER_prob"], args=self.args)
        else:
            experiences = self.sampler.collect(weights_to_use, HER_prob=self.args["HER_prob"], n_episodes=episodes)
        self.memory.add_batch(experiences)

    def train_model(self, epochs=2, stopping=False):
        """
        """
        old_weights = self.current_brain.get_weights()
        new_training = False
        if new_training:
            """
            Per ora questa strategia non funziona
            """
            experiences = self.memory.sample(self.n_batches, self.batch_size)
            experiences = sum(experiences, [])
            history = self.current_brain.train(experiences, 1, self.batch_size, stopping=stopping)
        else:
            history = self.current_brain.train(self.memory.old_sample(1), epochs, self.batch_size,
                                               stopping=stopping)
        new_weights = self.current_brain.get_weights()
        diff = old_weights - new_weights
        sum_diff = np.sum(diff)
        if not np.any(sum_diff):
            print("What")
        # Dovrei tenere conto delle history di tutti i batch non solo dell'ultimo
        history = {"loss": np.average(history.history["loss"]),
                   "val_loss": np.average(history.history["val_loss"]),
                   "probabilities_loss": np.average(history.history["probabilities_loss"]),
                   "value_loss": np.average(history.history["value_loss"]),
                   "val_probabilities_loss": np.average(history.history["val_probabilities_loss"]),
                   "val_value_loss": np.average(history.history["val_value_loss"])}
        self.decrease_HER_prob()

        return history

    def save_model(self):
        self.current_brain.save("{}current_model.h5".format(self.args["path_results"]))

    def decrease_HER_prob(self):
        min_HER_prob = 0.05
        if self.args["HER_decay_mode"] == "linear":
            decay_prob = 1 / self.args["n_epochs"]

            if self.args["HER_prob"] > min_HER_prob:
                self.args["HER_prob"] -= decay_prob
        elif self.args["HER_decay_mode"] == "exp":
            if self.args["HER_prob"] > min_HER_prob:
                self.args["HER_prob"] = np.power(self.args["HER_prob"], -self.args["HER_decay_rate"])
        else:
            pass
        # Update the infos (to print it on file)
        self.infos["HER_prob"] = self.args["HER_prob"]

