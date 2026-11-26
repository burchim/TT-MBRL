# Copyright 2021, Maxime Burchi.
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

# Gym
import gym

# Other
import embodied
import numpy as np
import cv2

class MemoryMaze2d(embodied.Env):

    """
    
    actions: 5
        0: noop
        1: left
        2: right
        3: up
        4: down
    
    """

    @property
    def obs_space(self):
        if self.lowd:
            spaces = {
                'observation': embodied.Space(np.uint8, (5 * 5 * 3,)),
                'reward': embodied.Space(np.float32),
                'is_first': embodied.Space(bool),
                'is_last': embodied.Space(bool),
                'is_terminal': embodied.Space(bool)
            }
        else:
            spaces = {
                'image': embodied.Space(np.uint8, (self.img_size[0], self.img_size[1], 3)),
                'reward': embodied.Space(np.float32),
                'is_first': embodied.Space(bool),
                'is_last': embodied.Space(bool),
                'is_terminal': embodied.Space(bool)
            }
        return spaces
    
    @property
    def act_space(self):
        return {
            'action': embodied.Space(np.int32, (), 0, 5),
            'reset': embodied.Space(bool),
        }
    
    def __init__(
            self,
            maze_size="15x15",
            img_size=(64, 64),
            lowd=True
    ):
        
        assert maze_size in ["9x9", "11x11", "13x13", "15x15"]

        # desactivate logging: "WARNING:absl:Cannot set velocity on Entity with no free joint."
        from absl import logging
        logging.set_verbosity(logging.ERROR)

        self.env_id = {
            "9x9": "memory_maze:MemoryMaze-9x9-ExtraObs-v0",
            "11x11": "memory_maze:MemoryMaze-11x11-ExtraObs-v0",
            "13x13": "memory_maze:MemoryMaze-13x13-ExtraObs-v0",
            "15x15": "memory_maze:MemoryMaze-15x15-ExtraObs-v0",
        }[maze_size]

        self.limit = {
            "9x9": 1000,
            "11x11": 2000,
            "13x13": 3000,
            "15x15": 4000,
        }[maze_size]
        
        self.maze_size = maze_size
        self.img_size = img_size

        self.env = gym.make(self.env_id)

        self.colors = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],

            [255, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
        ]

        self._done = True
        self.lowd = lowd

    def _reset(self):

        # Reset Env
        state = self.env.reset()

         # Set Position
        self.pos = [int(state['agent_pos'][0]), int(state['agent_pos'][1])]

        # Set targets Pos
        self.targets_pos = [[int(y), int(x)] for y, x in state['targets_pos']]

        # Maze Layout, uint8
        self.maze_layout = 255 * np.repeat(np.expand_dims(np.array(state['maze_layout']), axis=0), 3, axis=0)

        # Set Targets
        for color, (x, y) in zip(self.colors, self.targets_pos):
            assert (self.maze_layout[:, y, x] == np.array([255, 255, 255], dtype=np.uint8)).all()
            self.maze_layout[:, y, x] = np.array(color, dtype=np.uint8)

        # Set Current Target
        self.target_id = np.random.randint(0, len(self.targets_pos))

        # Add Walls
        maze_layout_walls = np.zeros((3, int(self.maze_size.split("x")[0]) + 2, int(self.maze_size.split("x")[1]) + 2))
        maze_layout_walls[:, 1:-1, 1:-1] = self.maze_layout
        self.maze_layout = maze_layout_walls

        # Get Observation
        self.obs = self.get_obs()

        # Reward
        reward = np.float32(0.0)

        # Done
        done = False

        # Is First
        is_first = True

        # Is_last
        is_last = False

        # Init Ep Step
        self.ep_step = 0
        self.episode_score = 0

        if self.lowd:
            return dict(
                observation=self.obs,
                reward=reward,
                is_first=is_first,
                is_last=is_last,
                is_terminal=done
            )
        else:
            return dict(
                image=self.obs,
                reward=reward,
                is_first=is_first,
                is_last=is_last,
                is_terminal=done
            )

    def get_obs(self, img_size=None):

        # target Color
        obs = np.ones((3, 5, 5), dtype=np.uint8) * np.expand_dims(np.expand_dims(np.array(self.colors[self.target_id], dtype=np.uint8), axis=-1), axis=-1)

        # layout
        obs[:, 1:-1, 1:-1] = self.maze_layout[:, self.pos[1]:self.pos[1]+3, self.pos[0]:self.pos[0]+3]

        # Resize Obs
        if self.lowd:
            obs = obs.flatten()
        else:
            obs = cv2.resize(np.transpose(obs, (1, 2, 0)), img_size if img_size != None else self.img_size, interpolation=cv2.INTER_NEAREST)

        return obs
    
    def render(self):
        return self.obs
    
    def get_new_target_id(self):

        while 1:
            target_id = np.random.randint(0, len(self.targets_pos))
            if target_id != self.target_id:
                return target_id
            
    def step(self, action):
        if action['reset'] or self._done:
            self._done = False
            obs = self._reset()
            return obs
        obs = self._step(action['action'])
        return obs

    def _step(self, action):

        action = action.item()

        if action == 0:

            # Return State
            reward = 0

        elif action == 1:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1], 1+self.pos[0] - 1] != np.array([0, 0, 0], dtype=np.uint8)).any():

                # Update Position
                self.pos[0] -= 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 2:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1], 1+self.pos[0] + 1] != np.array([0, 0, 0], dtype=np.uint8)).any():

                # Update Position
                self.pos[0] += 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 3:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1] - 1, 1+self.pos[0]] != np.array([0, 0, 0], dtype=np.uint8)).any():

                # Update Position
                self.pos[1] -= 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        elif action == 4:

            # Can move
            if (self.maze_layout[:, 1+self.pos[1] + 1, 1+self.pos[0]] != np.array([0, 0, 0], dtype=np.uint8)).any():

                # Update Position
                self.pos[1] += 1

                # Check if target pos
                if self.pos == self.targets_pos[self.target_id]:
                    self.target_id = self.get_new_target_id()
                    reward = 1
                else:
                    reward = 0

            # Return State
            else:
                reward = 0

        # Update Ep Step
        self.ep_step += 1
        self.episode_score += reward

        self.obs = self.get_obs()
        reward = np.float32(reward)
        is_first = False
        if self.ep_step >= self.limit:
            is_last = True
            done = True
        else:
            is_last = False
            done = False
        self._done = is_last

        if self.lowd:
            return dict(
                observation=self.obs,
                reward=reward,
                is_first=is_first,
                is_last=is_last,
                is_terminal=done
            )
        else:
            return dict(
                image=self.obs,
                reward=reward,
                is_first=is_first,
                is_last=is_last,
                is_terminal=done
            )
