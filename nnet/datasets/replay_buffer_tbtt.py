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

# NeuralNets
from nnet import datasets
from nnet import utils

# Other
import os
import random
import copy

class ReplayBufferTBTT(datasets.Dataset):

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
            buffer_name="ReplayBufferTBTT",
            start_index_shift=0
        ):
        super(ReplayBufferTBTT, self).__init__(num_workers=num_workers, batch_size=batch_size, collate_fn=collate_fn, shuffle=shuffle, root=root)

        assert num_workers <= 1, "sampling with more than 1 worker not implemented"

        # Buffer params
        self.buffer_name = buffer_name
        self.buffer_capacity = buffer_capacity
        self.epoch_length = epoch_length
        self.sample_length = sample_length
        self.start_index_shift = start_index_shift
        self.buffer_dir = os.path.join(root, self.buffer_name)

        self.num_steps = torch.tensor(0)
        self.episode_index = torch.tensor(0)
        self.num_eps = torch.tensor(0)
        self.batch_id = 0
        self.batch_episodes = {}
        self.start_indices = {}

        # Create Buffer Dir
        if not os.path.isdir(self.buffer_dir):
            os.makedirs(self.buffer_dir)

        # Distributed
        if self.num_workers > 0:

            # Moves the underlying storage to shared memory
            self.num_steps.share_memory_()
            self.episode_index.share_memory_()
            self.num_eps.share_memory_()

            # Persistent workers after each epoch
            self.persistent_workers = True

    def get_infos(self):
        return self.state_dict()

    def state_dict(self):
        return {
            "num_steps": self.num_steps, 
            "episode_index": self.episode_index,
            "num_eps": self.num_eps
        }
    
    def load_state_dict(self, state_dict):
        self.num_steps.fill_(state_dict.pop("num_steps"))
        self.episode_index.fill_(state_dict.pop("episode_index"))
        self.num_eps.fill_(state_dict.pop("num_eps"))

    def reset_buffer(self):
        self.num_steps.fill_(0)
        self.episode_index.fill_(0)
        self.num_eps.fill_(0)

    def enforce_capacity(self):

        # Pop episodes
        while self.num_steps > self.buffer_capacity:

            # Get oldest episode id
            oldest_episode_id = (self.episode_index - self.num_eps).item()

            # Pop oldest Episode
            oldest_episode = torch.load(os.path.join(self.buffer_dir, "{}.torch".format(oldest_episode_id)))

            # Update Number of steps
            self.num_steps -= len(oldest_episode[0])
            self.num_eps -= 1

    def append_episode(self, episode):

        # None episode
        if episode is None:
            return
        
        # Copy sample to avoid memory modif
        episode = copy.deepcopy(episode)

        # Save Sample
        torch.save(episode, os.path.join(self.buffer_dir, "{}.torch".format(self.episode_index)))

        # Update Index
        self.episode_index += 1
        self.num_eps += 1

        # Update Number of steps
        self.num_steps += len(episode[0])

        # enforse num_steps <= buffer_capacity
        self.enforce_capacity()

        return self.state_dict()

    def __len__(self):

        return self.epoch_length * self.batch_size

    def __getitem__(self, n):

        # Sample
        sample = self.sample()

        return sample
    
    def sample_episode(self):

        # Select Episode from main memory
        episode = torch.load(os.path.join(self.buffer_dir, "{}.torch".format(random.randint(self.episode_index - self.num_eps, self.episode_index-1))))

        return episode
    
    def sample(self):

        # Sample Episode
        if self.batch_id not in self.batch_episodes:
            self.batch_episodes[self.batch_id] = self.sample_episode()
            self.start_indices[self.batch_id] = self.batch_id * self.start_index_shift

        # Select sample from Episode
        sample = [v[self.start_indices[self.batch_id]: self.start_indices[self.batch_id] + self.sample_length] for v in self.batch_episodes[self.batch_id]]

        # Episode Finished -> sample new episode
        if len(sample[0]) < self.sample_length:

            # Need a while because some new sampled episodes may be too shorter than sample_length
            while len(sample[0]) < self.sample_length:

                # Sample New Episode
                self.batch_episodes[self.batch_id] = self.sample_episode()

                # Update start index
                self.start_indices[self.batch_id] = self.sample_length - len(sample[0])

                # Concat New traj
                sample = [torch.cat([v_pre, v[:self.start_indices[self.batch_id]]], dim=0) for v_pre, v in zip(sample, self.batch_episodes[self.batch_id])]

        # Update start index
        else:
            self.start_indices[self.batch_id] += self.sample_length

        # Update batch_id
        self.batch_id = 0 if self.batch_id==self.batch_size-1 else self.batch_id + 1

        return sample