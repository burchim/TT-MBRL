# Copyright 2026, Maxime Burchi.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# PyTorch
import torch
from torch import multiprocessing

# NeuralNets
from nnet import datasets
from nnet import utils

# Other
import os
import random
import collections

class ReplayBuffer(datasets.Dataset):

    def __init__(
            self, 
            num_workers, 
            batch_size, 
            root, 
            buffer_capacity,
            epoch_length, 
            sample_length,
            shuffle=True,
            collate_fn=utils.CollateFn(inputs_params=[{"axis": 0}, {"axis": 1}, {"axis": 2}, {"axis": 3}, {"axis": 4}, {"axis": 5}], targets_params=[]), 
            buffer_name="ReplayBuffer"
        ):
        super(ReplayBuffer, self).__init__(num_workers=num_workers, batch_size=batch_size, collate_fn=collate_fn, shuffle=shuffle, root=root)

        # Buffer Params
        self.buffer_name = buffer_name
        self.buffer_capacity = buffer_capacity
        self.epoch_length = epoch_length
        self.sample_length = sample_length
        self.buffer_dir = os.path.join(root, self.buffer_name)

        self.streams = collections.OrderedDict()
        self.traj_indices = collections.OrderedDict()
        self.num_steps = 0
        self.traj_keys = [] if num_workers==0 else multiprocessing.Manager().list()
        self.traj_keys_delay = []

        # Create Buffer Dir
        if not os.path.isdir(self.buffer_dir):
            os.makedirs(self.buffer_dir, exist_ok=True)

        # Multi Workers
        if self.num_workers > 0:

            # Persistent workers after each epoch
            self.persistent_workers = True

    def get_infos(self):

        return {
            "num_steps": self.num_steps,
        }

    def state_dict(self):
        return { 
            "traj_indices": self.traj_indices,
            "num_steps": self.num_steps,
            "traj_keys": list(self.traj_keys)
        }
    
    def load_state_dict(self, state_dict):
        self.traj_indices = state_dict.pop("traj_indices")
        self.num_steps = state_dict.pop("num_steps")

        # Load List keys
        while len(self.traj_keys) > 0:
            self.traj_keys.pop(0)
        self.traj_keys += state_dict.pop("traj_keys")

    def enforce_capacity(self):

        # Pop traj
        while self.num_steps > self.buffer_capacity:

            # Pop oldest Traj key
            self.traj_keys.pop(0)

            # Update Number of steps
            self.num_steps -= 1

    def append_step(self, sample, sample_id):

        # None sample
        if sample is None:
            return

        # Init sample_id structs
        if sample_id not in self.streams:
            self.streams[sample_id] = []
        if sample_id not in self.traj_indices:
            self.traj_indices[sample_id] = 0

        # Select stream
        stream = self.streams[sample_id]

        # Update Stream
        stream.append([s.clone() for s in sample])

        # Unfinished Trajectory
        if len(stream) < self.sample_length:
            return self.get_infos()
        assert len(stream) == self.sample_length

        # Create Traj Key
        traj_key = "{}_{}".format(sample_id, self.traj_indices[sample_id])

        # Save Trajectory every sample_length, reset ram buffer
        if self.traj_indices[sample_id] % self.sample_length == 0:
            traj = [torch.stack([stream[t][elt] for t in range(self.sample_length)], dim=0) for elt in range(len(stream[0]))]
            torch.save(traj, os.path.join(self.buffer_dir, traj_key + ".torch"))

        # Pop Stream first element
        self.streams[sample_id].pop(0)

        # Append to keys with delay of sample_length-1 steps
        self.traj_keys_delay.append(traj_key)
        traj_key_delay = "{}_{}".format(sample_id, self.traj_indices[sample_id]-self.sample_length+1)
        if traj_key_delay in self.traj_keys_delay:
            self.traj_keys.append(self.traj_keys_delay.pop(self.traj_keys_delay.index(traj_key_delay)))
            self.num_steps += 1

        # Update Traj Index
        self.traj_indices[sample_id] += 1

        # enforse num_steps <= buffer_capacity
        self.enforce_capacity()

        return self.get_infos()

    def __len__(self):

        return self.epoch_length * self.batch_size

    def __getitem__(self, n):

        # Sample
        sample = self.sample()

        return sample
    
    # Run in fork process, requires share mem
    def sample(self):        

        # Select Traj Key
        traj_key = random.choice(self.traj_keys)
        traj_id, traj_index = traj_key.split("_")
        traj_id, traj_index = int(traj_id), int(traj_index)

        # remainder samples to save traj
        remainder = traj_index % self.sample_length

        # Load traj from main memory
        if remainder==0:
            traj = torch.load(os.path.join(self.buffer_dir, "{}_{}.torch".format(traj_id, traj_index)))

        # Concat two nearest trajs
        else:
            traj_index_0 = traj_index - remainder
            traj_key_0 = "{}_{}".format(traj_id, traj_index_0)
            traj_0 = torch.load(os.path.join(self.buffer_dir, traj_key_0 + ".torch"))

            traj_index_1 = traj_index_0 + self.sample_length
            traj_key_1 = "{}_{}".format(traj_id, traj_index_1)
            traj_1 = torch.load(os.path.join(self.buffer_dir, traj_key_1 + ".torch"))

            traj = [torch.cat([elt_0[remainder:], elt_1[:remainder]], dim=0) for elt_0, elt_1 in zip(traj_0, traj_1)]

        return traj