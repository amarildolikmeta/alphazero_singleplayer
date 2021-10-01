"""
stable baselines not compatible with TF 2.2
"""
import numpy as np
from os import stat, environ
from time import time
from numbers import Number
from csv import writer
# from .azero_tree import AzeroTree
from utils.az_util import test_model


class Callback:
    def __init__(self, check_freq: int, save_path: str, verbose=True):
        self.check_freq = check_freq
        self.save_path = save_path
        self.n_calls = 0
        self.current_brain = None
        self.verbose = verbose
        self.debug_message = "****Callback****"

    def init_callback(self, model) -> None:
        self.current_brain = model.current_brain
        if self.verbose:
            print(self.debug_message)
            print("save_path: ", self.save_path)
            print("check_freq: ", self.check_freq)

    def on_step(self) -> bool:
        return True


class CheckpointModel(Callback):
    """
    Callback for saving a model (the check is done every ``check_freq`` steps)
    based on the training reward (in practice, we recommend using ``EvalCallback``).

    :param check_freq: (int)
    :param log_dir: (str) Path to the folder where the model will be saved.
    :param verbose: (int)
    """
    def __init__(self, check_freq: int, save_path: str, verbose=True):
        super(CheckpointModel, self).__init__(check_freq, save_path, verbose)
        self.debug_message = "****CheckpointModelCallback****"

    def init_callback(self, model) -> None:
        super(CheckpointModel, self).init_callback(model)

    def on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            self.current_brain.model.save("{}current_model.h5".format(self.save_path))
            if self.verbose: print("Checkpoint done")
        self.n_calls += 1
        return True


class TestModel(Callback):
    """
    Callback to test the model (reward, solved episodes percentage)
    """
    def __init__(self, check_freq: int, save_path: str, test_size: int, verbose=True, sampler=None,
                 tree_maker=None):
        super(TestModel, self).__init__(check_freq, save_path, verbose)
        self.n_test = test_size
        self.sampler = sampler
        self.infos = None
        self.env = None
        self.args = None
        self.tree = None
        self.tree_maker = tree_maker
        self.debug_message = "****TestModelCallback****"
        self.epoch = 0

    def init_callback(self, model) -> None:
        self.infos = model.infos
        self.env = model.env
        self.args = model.args
        self.epoch = model.infos['epoch']
        super(TestModel, self).init_callback(model)

    def on_step(self) -> bool:
        t0 = time()
        self.epoch = self.infos['epoch']
        if self.n_calls % self.check_freq == 0:  # Start at the beginning
            # Only known method to avoid memory allocation on gpu
            environ['CUDA_VISIBLE_DEVICES'] = '-1'
            if self.args["max_processes"] == 1:
                if self.tree is None:
                    if self.tree_maker is None:
                        raise ValueError("Provide a Tree making function")
                    else:
                        self.tree = self.tree_maker(self.env)
                    self.tree.set_brain(self.current_brain)
                results = test_model(epoch_print=self.epoch, env=self.env, training_tree=self.tree,
                                     n_episodes=self.n_test, args=self.args,
                                     weights=self.current_brain.model.get_weights())
            else:
                # I need to modify here if I want to pass epoch to parallel sampling
                results = self.sampler.collect(self.current_brain.model.get_weights())
            for k in results[0].keys():
                # cannot do the mean of list element
                if not hasattr(results[0][k], '__len__'):
                    if isinstance(results[0][k], Number):
                        self.infos[k] = np.mean(list(d[k] for d in results))
                if k == 'return':
                    self.infos['return_std'] = np.std(list(d[k] for d in results))
            # Restore GPU allocation
            environ['CUDA_VISIBLE_DEVICES'] = '0'
        self.n_calls += 1
        self.infos["t-testing"] = time()-t0
        # self.epoch += 1
        return True


class SaveInfo(Callback):
    """
    Callback for saving a model (the check is done every ``check_freq`` steps)
    based on the training reward (in practice, we recommend using ``EvalCallback``).

    :param check_freq: (int)
    :param log_dir: (str) Path to the folder where the model will be saved.
    :param verbose: (int)
    """
    def __init__(self, check_freq: int, save_path: str, verbose=True):
        super(SaveInfo, self).__init__(check_freq, save_path, verbose)
        self.infos = None
        self.history = None
        self.model = None
        self.debug_message = "****SaveInfoCallback****"

    def init_callback(self, model) -> None:
        self.infos = model.infos
        self.history = model.history
        self.model = model
        super(SaveInfo, self).init_callback(model)

    @staticmethod
    def print_as_csv(data, path):
        with open(path, 'a') as f:
            w = writer(f)
            if stat(path).st_size == 0:
                w.writerow(data.keys())
                w.writerow(data.values())
            else:
                w.writerow(data.values())

    @staticmethod
    def print_to_file(data, path):
        keys = list(data.keys())
        values = list(data.values())
        with open(path, "a") as f:

            if stat(path).st_size == 0:
                for k in keys:
                    f.write("{0:20}".format(k))
                f.write("\n")
            for v in values:
                f.write("{:<20.2E}".format(v))

            f.write("\n")

    def on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0 and self.n_calls != 0:
            self.print_to_file(self.infos, "{}info.txt".format(self.save_path))
            self.print_to_file(self.model.history, "{}history.txt".format(self.save_path))
            self.print_as_csv(self.infos, "{}monitor.csv".format(self.save_path))
        self.n_calls += 1
        return True
