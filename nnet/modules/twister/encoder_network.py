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
from nnet import distributions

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
        stoch_size=32, 
        discrete=32, 
        dist_weight_init="xavier_uniform", 
        dist_bias_init="zeros",
        uniform_mix=0.01,
        resnet=False,
    ):
        super(EncoderNetwork, self).__init__()

        # Params
        self.dim_input_cnn = dim_input_cnn
        self.dim_cnn = dim_cnn
        self.image_size = image_size
        self.latent_size = latent_size
        self.stoch_size = stoch_size
        self.discrete = discrete
        self.uniform_mix = uniform_mix

        if image_size==(64, 64):
            dim_layers = [dim_cnn, 2*dim_cnn, 4*dim_cnn, 8*dim_cnn]
        elif image_size==(5, 5):
            dim_layers = [8*dim_cnn]
        else:
            raise Exception("Incorrect image size {}".format(image_size))
        self.dim_out_cnn = self.latent_size[0]*self.latent_size[1]*dim_layers[-1]
        if len(dim_layers) > 1:

            # ResNet
            if resnet:

                self.cnn = nn.Sequential()
                for state_i in range(len(dim_layers)):

                    # Down Layer
                    self.cnn.append(modules.Conv2d(
                        in_channels=dim_input_cnn if state_i==0 else dim_layers[state_i-1], 
                        out_channels=dim_layers[state_i], 
                        kernel_size=4, 
                        stride=2, 
                        padding="same"
                    ))

                    # Residual Layers: norm->act->conv -> norm->act->conv -> residual
                    self.cnn.append(modules.ResNetV2Block(
                        in_features=dim_layers[state_i],
                        out_features=dim_layers[state_i],
                        kernel_size=3,
                        stride=1,
                        norm=norm,
                        act_fun=act_fun,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias=norm is None
                    ))

            # Default
            else:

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

        # Representation Network: concat features -> logits
        self.representation_network = modules.Linear(
            in_features=self.dim_out_cnn,
            out_features=discrete * stoch_size if discrete else 2 * stoch_size,
            weight_init=dist_weight_init, 
            bias_init=dist_bias_init, 
        )

    def get_dist(self, state):

        return torch.distributions.Independent(distributions.OneHotDist(logits=state['logits'], uniform_mix=self.uniform_mix), 1)

    def forward_cnn(self, x):

        shape = x.shape

        # (B, L, C, H, W) -> (B*L, C, H, W) / (B, C, H, W) -> (B, C, H, W)
        x = x.reshape((-1,) + shape[-3:])

        # (N, C, H, W) -> (N, D, h, w)
        x = self.cnn(x)

        # (N, D, h, w) -> (B, L, D*h*w) / (N, D, h, w) -> (B, D*h*w)
        x = x.reshape(shape[:-3] + (self.dim_out_cnn,))

        return x
    
    def forward(self, inputs):

        outputs = self.forward_cnn(inputs)

        # Dist params
        dist_params = {'logits': self.representation_network(outputs).reshape(outputs.shape[:-1] + (self.stoch_size, self.discrete))}

        # Sample
        stoch = self.get_dist(dist_params).rsample()

        # Return State
        return {"stoch": stoch, **dist_params}