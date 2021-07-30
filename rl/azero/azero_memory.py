###############################################################################
# The copyright of this code, including all portions, content, design, text,  #
# output and the selection and arrangement of the subroutines is owned by     #
# the Authors and by CNR, unless otherwise indicated, and is protected by the #
# provisions of the Italian Copyright law.                                    #
#                                                                             #
# All rights reserved. This software may not be reproduced or distributed, in #
# whole or in part, without the prior written permission of the Authors.      #
# However, reproduction and distribution, in whole or in part, by non-profit, #
# research or educational institutions for their own use is permitted if      #
# proper credit is given, with full citation, and copyright is acknowledged.  #
# Any other reproduction or distribution, in whatever form and by whatever    #
# media, is expressly prohibited without the prior written consent of the     #
# Authors. For further information, please contact CNR.                       #
# Contact person:           enrico.prati@cnr.it                               #
#                                                                             #
# Concept and development:  Lorenzo Moro, Enrico Prati                        #
# Year:                     2019                                              #
# Istituto di Fotonica e Nanotecnologie - Consiglio Nazionale delle Ricerche  #
###############################################################################

import collections 
import random
import numpy as np


class AzeroMemory:   # stored as ( s, pi, z )
    
    def __init__(self, max_capacity=4000, delta_expand=1000, combined_q=True, fraction_new_experiences=0.1):
        """
        La memoria viene inizializzata ed è tutta disponibile. Per renderla dinamica
        chiamare set_adaptive_capacity e specificare l'incremento
        """
        
        self.max_capacity = max_capacity
        self.capacity = max_capacity
        self.delta_expand = delta_expand
        
        self.samples = collections.deque(maxlen=self.capacity)
        self.probabilities = collections.deque(maxlen=self.capacity)
        self.fraction_new_experiences = fraction_new_experiences
        self.combined_q = combined_q
        if self.combined_q:
            self.last_sample = None # Combined-Q strategy replay

    def reset(self):
        self.capacity = self.max_capacity
        self.samples = collections.deque(maxlen=self.capacity)
        self.probabilities = collections.deque(maxlen=self.capacity)

    def add(self, sample, probability=None):
        self.samples.append(sample)
        if probability is not None:
            self.probabilities.append(probability)
            
    def set_adaptive_capacity(self, delta_expand):
        
        self.delta_expand = delta_expand
        self.capacity = len(self.samples) + delta_expand
        self.samples = collections.deque(self.samples, maxlen=self.capacity)
        self.probabilities = collections.deque(self.probabilities, maxlen=self.capacity)
            
    def extend_memory(self):
        
        if self.capacity <= self.max_capacity:
            self.capacity += self.delta_expand
            self.samples = collections.deque(self.samples, maxlen=self.capacity)
            self.probabilities = collections.deque(self.probabilities, maxlen=self.capacity)
        
    @staticmethod
    def softmax(x):
        """Compute softmax values for each sets of scores in x."""
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()
            
    def add_batch(self, sample_batch, probability_batch=None):
        # that's the reason why I need deque class
        # extend could be very slow with arrays
        self.samples.extend(sample_batch)
        if self.combined_q:
            self.last_sample = sample_batch
        
        if probability_batch is not None:
            self.probabilities.extend(probability_batch)
        # shuffle data just in case
        #np.random.shuffle(self.samples)

    def sample(self, n_batches, batch_size):
        """
        Return a list of minibatches. Half of the data come from old memories, half from the most recent experiences.
        @param n_batches: number of batches
        @param batch_size: number of experiences in a batch
        @return:
        """

        batches = []
        new_batch = collections.deque()
        fraction_of_new_exps = self.fraction_new_experiences
        n_new_exps = int(batch_size*fraction_of_new_exps)
        n_old_exps = batch_size - n_new_exps

        for _ in range(n_batches):
            old_exp = random.sample(self.samples, n_old_exps)
            new_exp = random.sample(self.last_sample, n_new_exps)

            new_batch.extend(old_exp)
            new_batch.extend(new_exp)
            #new_batch = np.concatenate((old_exp, new_exp))
            np.random.shuffle(new_batch)
            batches.append(list(new_batch))
            new_batch.clear()

        return batches

    def old_sample(self, n, uniform_sampling=True):
        """
        """
        if n <= 1:
            n = int(len(self.samples)*n)
        if n > len(self.samples):
            n = len(self.samples)
        batch = collections.deque()
        
        if uniform_sampling:
            batch.extend(random.sample(self.samples, n))
        else:
            probabilities = AzeroMemory.softmax(self.probabilities)
            idx = np.random.choice(len(self.samples), n, p=probabilities, replace=False)
            batch.extend(np.asarray(self.samples)[idx])
            
        if self.combined_q:
            batch.extend(self.last_sample)
        
        return batch
        
    def clean_samples(self, n):
        
        for _ in range(n):
        
            states = [e[0].flatten().tolist() for e in self.samples]
            probabilities = [e[1] for e in self.samples]
            winners = [e[2] for e in self.samples]
            
            out = collections.Counter([tuple(i) for i in states])
            
            most_common_states = list(out.most_common(1)[0][0])
            
            idxs = [i for i, el in enumerate(states) if el==most_common_states]
            new_samples = [el for i, el in enumerate(self.samples) if i not in idxs]
                
            mean_winner = np.mean(winners)
            mean_probabilities = np.asarray([sum(x) for x in zip(*probabilities)])/(len(probabilities))
            
            new_samples.append((np.asarray(most_common_states), mean_probabilities, mean_winner))
            
            self.samples = collections.deque(maxlen=self.capacity)
            self.add_batch(new_samples)
    
    def get_all(self):
        return self.samples
    
    def load_form_file(self, path):
        samples, probabilities = np.load(path, allow_pickle=True)
        self.max_capacity = len(samples)
        self.capacity = self.max_capacity
        self.samples = collections.deque(maxlen=self.capacity)
        self.probabilities = collections.deque(maxlen=self.capacity)
        self.add_batch(samples, probabilities)
        
    def save_to_file(self, path):
        
        np.save(path, (self.samples, self.probabilities), allow_pickle=True, fix_imports=True)
