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
import torch.nn as nn

# NeuralNets
from nnet import modules

class EncoderNetwork(nn.Module):

    def __init__(
        self, 
        dim_input_cnn=3, 
        dim_cnn=32, 
        act_fun=nn.SiLU, 
        weight_init="dreamerv3_normal", 
        bias_init="zeros", 
        norm={"class": "LayerNorm", "params": {"eps": 1e-3}}, 
        image_size=(64, 64),
        latent_size=(4, 4),

    ):
        super(EncoderNetwork, self).__init__()

        # Params
        self.dim_input_cnn = dim_input_cnn
        self.dim_cnn = dim_cnn
        self.image_size = image_size
        self.latent_size = latent_size

        if image_size==(64, 64):
            dim_layers = [dim_cnn, 2*dim_cnn, 4*dim_cnn, 8*dim_cnn]
        elif image_size==(5, 5):
            dim_layers = [8*dim_cnn]
        else:
            raise Exception("Incorrect image size {}".format(image_size))
        self.dim_out_cnn = self.latent_size[0]*self.latent_size[1]*dim_layers[-1]
        if len(dim_layers) > 1:
            self.cnn = modules.ConvNeuralNetwork(  
                dim_input=self.dim_input_cnn,
                dim_layers=dim_layers,
                kernel_size=4,
                strides=2,
                act_fun=act_fun,
                padding="same",
                weight_init=weight_init, 
                bias_init=bias_init,
                norm=norm,
                channels_last=False,
                bias=norm is None
            )
        else:
            self.cnn = modules.ConvNeuralNetwork(  
                dim_input=self.dim_input_cnn,
                dim_layers=dim_layers,
                kernel_size=5,
                strides=1,
                act_fun=act_fun,
                padding="valid",
                weight_init=weight_init, 
                bias_init=bias_init,
                norm=norm,
                channels_last=False,
                bias=norm is None
            )

    def forward_cnn(self, x):

        shape = x.shape

        # (B, L, C, H, W) -> (B*L, C, H, W) / (B, C, H, W) -> (B, C, H, W)
        x = x.reshape((-1,) + shape[-3:])

        # (N, C, H, W) -> (N, D, h, w)
        x = self.cnn(x)

        # (N, D, h, w) -> (B, L, D*h*w) / (N, D, h, w) -> (N, D*h*w)
        x = x.reshape(shape[:-3] + (self.dim_out_cnn,))

        return x

    def forward(self, inputs):

        outputs = self.forward_cnn(inputs)

        return outputs