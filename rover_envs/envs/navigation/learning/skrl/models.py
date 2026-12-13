import torch
import torch.nn as nn
from skrl.models.torch.base import Model as BaseModel
from skrl.models.torch.deterministic import DeterministicMixin
from skrl.models.torch.gaussian import GaussianMixin
from skrl.utils.spaces.torch import unflatten_tensorized_space

# Import general model utilities
from rover_envs.learning.models import MODEL_REGISTRY, get_activation, register_model


def split_observations(observations, mlp_input_size, legacy_encoder_slice=False):
    """Split concatenated observations into direct MLP inputs and encoder inputs.

    Checkpoints trained before the slice fix (the bundled ``best_agent_*.pt`` files and runs
    up to early October 2026) fed the encoder the last MLP input and dropped the final
    encoder value. ``legacy_encoder_slice=True`` reproduces that input layout exactly.
    """
    if legacy_encoder_slice:
        return observations[:, :mlp_input_size], observations[:, mlp_input_size - 1:-1]
    return observations[:, :mlp_input_size], observations[:, mlp_input_size:]


class HeightmapEncoder(nn.Module):
    def __init__(self, in_channels, encoder_features=[80, 60], encoder_activation="leaky_relu"):
        super().__init__()
        self.encoder_layers = nn.ModuleList()
        for feature in encoder_features:
            self.encoder_layers.append(nn.Linear(in_channels, feature))
            self.encoder_layers.append(get_activation(encoder_activation))
            in_channels = feature

    def forward(self, x):
        for layer in self.encoder_layers:
            x = layer(x)
        return x


class ConvHeightmapEncoder(nn.Module):
    def __init__(self, in_channels, encoder_features=[16, 32], encoder_activation="leaky_relu"):
        super().__init__()
        self.heightmap_size = torch.sqrt(torch.tensor(in_channels)).int()
        kernel_size = 3
        stride = 1
        padding = 1
        self.encoder_layers = nn.ModuleList()
        in_channels = 1  # 1 channel for heightmap
        for feature in encoder_features:
            self.encoder_layers.append(
                nn.Conv2d(in_channels, feature, kernel_size=kernel_size, stride=stride, padding=padding, bias=False))
            self.encoder_layers.append(nn.BatchNorm2d(feature))
            # self.encoder_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            self.encoder_layers.append(get_activation(encoder_activation))
            self.encoder_layers.append(nn.Conv2d(feature, feature, kernel_size=kernel_size,
                                       stride=stride, padding=padding, bias=False))
            self.encoder_layers.append(nn.BatchNorm2d(feature))
            self.encoder_layers.append(get_activation(encoder_activation))
            self.encoder_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = feature
        out_channels = in_channels
        flatten_size = [self.heightmap_size, self.heightmap_size]
        for _ in encoder_features:
            w = (flatten_size[0] - kernel_size + 2 * padding) // stride + 1
            h = (flatten_size[1] - kernel_size + 2 * padding) // stride + 1
            w = (w - 2) // 2 + 1
            h = (h - 2) // 2 + 1
            flatten_size = [w, h]

        self.conv_out_features = out_channels * flatten_size[0] * flatten_size[1]
        features = [80, 60]

        self.mlps = nn.ModuleList()
        in_channels = self.conv_out_features
        for feature in features:
            self.mlps.append(nn.Linear(in_channels, feature))
            self.mlps.append(get_activation(encoder_activation))
            in_channels = feature

        self.out_features = features[-1]

    def forward(self, x):
        # x is a flattened heightmap, reshape it to 2D
        x = x.view(-1, 1, self.heightmap_size, self.heightmap_size)
        for layer in self.encoder_layers:
            x = layer(x)

        x = x.view(-1, self.conv_out_features)
        for layer in self.mlps:
            x = layer(x)
        return x













@register_model("GaussianPolicyConv")
class GaussianPolicyConv(GaussianMixin, BaseModel):
    """Gaussian policy network with convolutional encoder (outputs action distributions)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=5,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(
            self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum"
        )

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        action_space = action_space.shape[0]
        self.mlp.append(nn.Linear(in_channels, action_space))
        self.mlp.append(nn.Tanh())
        self.log_std_parameter = nn.Parameter(torch.zeros(action_space))

    def compute(self, states, role="actor"):
        # Split the states into proprioception and heightmap if the heightmap is used.

        if self.encoder_input_size is None:
            x = states["observations"]
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input)], dim=1)

        # states = self.tensor_to_space(states["observations"], self.observation_space)
        # encoder_output = self.encoder(states["height_scan"])
        # x = torch.cat([states["actions"], states["distance"], states["heading"], states["angle_diff"], encoder_output], dim=1)

        # Compute the output of the MLP.
        for layer in self.mlp:
            x = layer(x)

        return x, {"log_std": self.log_std_parameter}

@register_model("ValueNetworkConv")
class ValueNetworkConv(DeterministicMixin, BaseModel):
    """Value network model with convolutional encoder for state value estimation."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=4,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        action_space = action_space.shape[0]
        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        self.mlp.append(nn.Linear(in_channels, 1))

    def compute(self, states, role="actor"):
        if self.encoder_input_size is None:
            x = states["observations"]
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input)], dim=1)

        for layer in self.mlp:
            x = layer(x)

        return x, {}

@register_model("DeterministicPolicyConv")
class DeterministicPolicyConv(DeterministicMixin, BaseModel):
    """Deterministic policy network with convolutional encoder (outputs specific actions)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=4,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[8, 16, 32, 64],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the deterministic actor model with convolutional encoder.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_layers (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        action_space = action_space.shape[0]
        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        self.mlp.append(nn.Linear(in_channels, action_space))

    def compute(self, states, role="actor"):
        if self.encoder_input_size is None:
            x = states["observations"]
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input)], dim=1)

        for layer in self.mlp:
            x = layer(x)

        return x, {}


@register_model("CriticConv")
class CriticConv(DeterministicMixin, BaseModel):
    """Critic model with convolutional encoder."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=4,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[8, 16, 32, 64],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the critic model with convolutional encoder.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_layers (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        self.mlp.append(nn.Linear(in_channels, 1))

    def compute(self, states, role="actor"):
        if self.encoder_input_size is None:
            x = torch.cat([states["observations"], states["taken_actions"]], dim=1)
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input), states["taken_actions"]], dim=1)

        for layer in self.mlp:
            x = layer(x)

        return x, {}


# create agent that has has to layered fully connected encoder for the 1000 resnet features, the other five features will skip the encoder and go directly to the 3 layered mlp
@register_model("GaussianPolicyResnet")
class GaussianPolicyResnet(GaussianMixin, BaseModel):
    """Gaussian policy network with ResNet encoder (outputs action distributions)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=5,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(
            self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum"
        )

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = observation_space.shape[0] - mlp_input_size
        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = HeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels = self.mlp_input_size + encoder_layers[-1]

        self.mlp = nn.ModuleList()

        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        action_space = action_space.shape[0]
        self.mlp.append(nn.Linear(in_channels, action_space))
        self.mlp.append(nn.Tanh())
        self.log_std_parameter = nn.Parameter(torch.zeros(action_space))

    def compute(self, states, role="actor"):
        if self.encoder_input_size is None:
            x = states["observations"]
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input)], dim=1)

        for layer in self.mlp:
            x = layer(x)
        return x, {"log_std": self.log_std_parameter}
    

@register_model("ValueNetworkResnet")
class ValueNetworkResnet(DeterministicMixin, BaseModel):
    """Value network model with ResNet encoder for state value estimation."""
    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=4,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        legacy_encoder_slice=False,
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)

        self.mlp_input_size = mlp_input_size
        self.legacy_encoder_slice = legacy_encoder_slice
        self.encoder_input_size = observation_space.shape[0] - mlp_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = HeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels = self.mlp_input_size + encoder_layers[-1]

        self.mlp = nn.ModuleList()

        action_space = action_space.shape[0]
        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        self.mlp.append(nn.Linear(in_channels, 1))

    def compute(self, states, role="actor"):
        if self.encoder_input_size is None:
            x = states["observations"]
        else:
            x, encoder_input = split_observations(states["observations"], self.mlp_input_size, self.legacy_encoder_slice)
            x = torch.cat([x, self.encoder(encoder_input)], dim=1)

        for layer in self.mlp:
            x = layer(x)

        return x, {}
    

@register_model("GaussianPolicyConvDict")
class GaussianPolicyConvDict(GaussianMixin, BaseModel):
    """Gaussian policy network with convolutional encoder (outputs action distributions)."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=5,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(
            self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum"
        )

        self.mlp_input_size = mlp_input_size
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        action_space = action_space.shape[0]
        self.mlp.append(nn.Linear(in_channels, action_space))
        self.mlp.append(nn.Tanh())
        self.log_std_parameter = nn.Parameter(torch.zeros(action_space))

    def compute(self, states, role="actor"):

        states = unflatten_tensorized_space(self.observation_space, states["observations"])
        encoder_output = self.encoder(states["height_scan"])
        x = torch.cat([states["actions"], states["distance"], states["heading"], states["angle_diff"], encoder_output], dim=1)

        # Compute the output of the MLP.
        for layer in self.mlp:
            x = layer(x)

        return x, {"log_std": self.log_std_parameter}

@register_model("ValueNetworkConvDict")
class ValueNetworkConvDict(DeterministicMixin, BaseModel):
    """Value network model with convolutional encoder for state value estimation."""

    def __init__(
        self,
        observation_space,
        action_space,
        device,
        mlp_input_size=4,
        mlp_layers=[256, 160, 128],
        mlp_activation="leaky_relu",
        encoder_input_size=None,
        encoder_layers=[80, 60],
        encoder_activation="leaky_relu",
        **kwargs,
    ):
        """Initialize the Gaussian neural network model.

        Args:
            observation_space (gym.spaces.Space): The observation space of the environment.
            action_space (gym.spaces.Space): The action space of the environment.
            device (torch.device): The device to use for computation.
            encoder_features (list): The number of features for each encoder layer.
            encoder_activation (str): The activation function to use for each encoder layer.
        """
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)

        self.mlp_input_size = mlp_input_size
        self.encoder_input_size = encoder_input_size

        in_channels = self.mlp_input_size
        if self.encoder_input_size is not None:
            self.encoder = ConvHeightmapEncoder(self.encoder_input_size, encoder_layers, encoder_activation)
            in_channels += self.encoder.out_features

        self.mlp = nn.ModuleList()

        action_space = action_space.shape[0]
        for feature in mlp_layers:
            self.mlp.append(nn.Linear(in_channels, feature))
            self.mlp.append(get_activation(mlp_activation))
            in_channels = feature

        self.mlp.append(nn.Linear(in_channels, 1))

    def compute(self, states, role="actor"):
        
        states = unflatten_tensorized_space(self.observation_space, states["observations"])
        encoder_output = self.encoder(states["height_scan"])
        x = torch.cat([states["actions"], states["distance"], states["heading"], states["angle_diff"], encoder_output], dim=1)


        for layer in self.mlp:
            x = layer(x)

        return x, {}


def _depth_encoder(pixel_count, output_features):
    if pixel_count != 64 * 64:
        raise ValueError(f"Depth policy requires 64x64 images, got {pixel_count} pixels")
    return nn.Sequential(
        nn.Unflatten(1, (1, 64, 64)),
        nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.LeakyReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.LeakyReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.LeakyReLU(),
        nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        nn.Linear(64 * 4 * 4, output_features), nn.LeakyReLU(),
    )


@register_model("GaussianPolicyDepth")
class GaussianPolicyDepth(GaussianPolicyResnet):
    """Trainable depth CNN and feedforward Gaussian actor; no RGB encoder."""

    def __init__(self, *args, encoder_layers=(80, 60), mlp_input_size=5, legacy_encoder_slice=False, **kwargs):
        if legacy_encoder_slice:
            raise ValueError("Depth models were only ever trained with the corrected encoder slice")
        super().__init__(*args, encoder_layers=encoder_layers, mlp_input_size=mlp_input_size, **kwargs)
        self.encoder = _depth_encoder(self.encoder_input_size, encoder_layers[-1])


@register_model("ValueNetworkDepth")
class ValueNetworkDepth(ValueNetworkResnet):
    """Trainable depth CNN and value network."""

    def __init__(self, *args, encoder_layers=(80, 60), mlp_input_size=5, legacy_encoder_slice=False, **kwargs):
        if legacy_encoder_slice:
            raise ValueError("Depth models were only ever trained with the corrected encoder slice")
        super().__init__(*args, encoder_layers=encoder_layers, mlp_input_size=mlp_input_size, **kwargs)
        self.encoder = _depth_encoder(self.encoder_input_size, encoder_layers[-1])


class _DepthLSTMCore(nn.Module):
    """Depth CNN plus direct inputs, then an LSTM, for skrl's PPO_RNN.

    Rollouts run one step at a time with carried (h, c). Updates receive ``sequence_length``
    consecutive steps per sequence and zero the state after any step that ended an episode.
    """

    def __init__(self, observation_size, num_envs, mlp_input_size, encoder_features, hidden_size,
                 num_layers, sequence_length):
        super().__init__()
        self.mlp_input_size = mlp_input_size
        self.num_envs = num_envs
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.encoder = _depth_encoder(observation_size - mlp_input_size, encoder_features)
        self.lstm = nn.LSTM(mlp_input_size + encoder_features, hidden_size, num_layers=num_layers, batch_first=True)

    def specification(self):
        size = (self.num_layers, self.num_envs, self.hidden_size)
        return {"rnn": {"sequence_length": self.sequence_length, "sizes": [size, size]}}

    def features(self, inputs):
        direct, depth = split_observations(inputs["observations"], self.mlp_input_size)
        return torch.cat([direct, self.encoder(depth)], dim=1)

    def forward(self, inputs, training):
        return self.memory(self.features(inputs), inputs, training)

    def memory(self, x, inputs, training):
        """Run the LSTM over per-step features ``x``; outputs keep the row order of ``x``."""
        hidden, cell = inputs["rnn"][0], inputs["rnn"][1]
        if not training:
            output, (hidden, cell) = self.lstm(x.unsqueeze(1), (hidden, cell))
            return output.flatten(0, 1), [hidden, cell]

        length = self.sequence_length
        x = x.view(-1, length, x.shape[-1])
        # Stored states are per step; each sequence starts from the state at its first step.
        hidden = hidden.view(self.num_layers, -1, length, hidden.shape[-1])[:, :, 0].contiguous()
        cell = cell.view(self.num_layers, -1, length, cell.shape[-1])[:, :, 0].contiguous()
        done = inputs.get("terminated")
        if inputs.get("truncated") is not None:
            done = inputs["truncated"] if done is None else done | inputs["truncated"]
        if done is None or not torch.any(done):
            output, (hidden, cell) = self.lstm(x, (hidden, cell))
            return output.flatten(0, 1), [hidden, cell]
        done = done.view(-1, length)
        cuts = [0] + (done[:, :-1].any(dim=0).nonzero(as_tuple=True)[0] + 1).tolist() + [length]
        outputs = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            output, (hidden, cell) = self.lstm(x[:, start:end], (hidden, cell))
            ended = done[:, end - 1]
            hidden, cell = hidden.clone(), cell.clone()
            hidden[:, ended] = 0
            cell[:, ended] = 0
            outputs.append(output)
        return torch.cat(outputs, dim=1).flatten(0, 1), [hidden, cell]


def _mlp(in_features, layers, activation, out_features):
    modules = []
    for feature in layers:
        modules += [nn.Linear(in_features, feature), get_activation(activation)]
        in_features = feature
    modules.append(nn.Linear(in_features, out_features))
    return nn.Sequential(*modules)


@register_model("GaussianPolicyDepthLSTM")
class GaussianPolicyDepthLSTM(GaussianMixin, BaseModel):
    """Depth CNN, LSTM memory and Gaussian actor head (use with PPO_LSTM)."""

    def __init__(self, observation_space, action_space, device, num_envs, mlp_input_size=5,
                 mlp_layers=(160, 128), mlp_activation="leaky_relu", encoder_layers=(80, 60),
                 lstm_hidden_size=128, lstm_num_layers=1, sequence_length=20, **kwargs):
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(
            self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0, reduction="sum"
        )
        self.core = _DepthLSTMCore(observation_space.shape[0], num_envs, mlp_input_size, encoder_layers[-1],
                                   lstm_hidden_size, lstm_num_layers, sequence_length)
        self.head = nn.Sequential(_mlp(lstm_hidden_size, mlp_layers, mlp_activation, action_space.shape[0]), nn.Tanh())
        self.log_std_parameter = nn.Parameter(torch.zeros(action_space.shape[0]))

    def get_specification(self):
        return self.core.specification()

    def compute(self, inputs, role="actor"):
        x, rnn = self.core(inputs, self.training)
        return self.head(x), {"log_std": self.log_std_parameter, "rnn": rnn}


@register_model("ValueNetworkDepthLSTM")
class ValueNetworkDepthLSTM(DeterministicMixin, BaseModel):
    """Depth CNN, LSTM memory and value head (use with PPO_LSTM)."""

    def __init__(self, observation_space, action_space, device, num_envs, mlp_input_size=5,
                 mlp_layers=(160, 128), mlp_activation="leaky_relu", encoder_layers=(80, 60),
                 lstm_hidden_size=128, lstm_num_layers=1, sequence_length=20, **kwargs):
        BaseModel.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        DeterministicMixin.__init__(self, clip_actions=False)
        self.core = _DepthLSTMCore(observation_space.shape[0], num_envs, mlp_input_size, encoder_layers[-1],
                                   lstm_hidden_size, lstm_num_layers, sequence_length)
        self.head = _mlp(lstm_hidden_size, mlp_layers, mlp_activation, 1)

    def get_specification(self):
        return self.core.specification()

    def compute(self, inputs, role="actor"):
        x, rnn = self.core(inputs, self.training)
        return self.head(x), {"rnn": rnn}


class _MemoryGate(nn.Module):
    """Adaptive memory: per-unit mix of the LSTM output and a memory-free skip path.

    ``g = sigmoid(W [features, h])``; the head sees ``g * h + (1 - g) * proj(features)``, so the
    network can rely on memory where it helps and bypass it where the current frame is enough.
    """

    def __init__(self, feature_size, hidden_size):
        super().__init__()
        self.skip = nn.Linear(feature_size, hidden_size)
        self.gate = nn.Linear(feature_size + hidden_size, hidden_size)

    def forward(self, features, memory):
        g = torch.sigmoid(self.gate(torch.cat([features, memory], dim=1)))
        return g * memory + (1 - g) * self.skip(features), g


@register_model("GaussianPolicyDepthLSTMGated")
class GaussianPolicyDepthLSTMGated(GaussianPolicyDepthLSTM):
    """GaussianPolicyDepthLSTM with a gated skip path around the LSTM (use with PPO_LSTM_GATED)."""

    def __init__(self, *args, mlp_input_size=5, encoder_layers=(80, 60), lstm_hidden_size=128, **kwargs):
        super().__init__(*args, mlp_input_size=mlp_input_size, encoder_layers=encoder_layers,
                         lstm_hidden_size=lstm_hidden_size, **kwargs)
        self.mix = _MemoryGate(mlp_input_size + encoder_layers[-1], lstm_hidden_size)
        self.last_gate_mean = None

    def compute(self, inputs, role="actor"):
        features = self.core.features(inputs)
        memory, rnn = self.core.memory(features, inputs, self.training)
        x, g = self.mix(features, memory)
        self.last_gate_mean = g.mean().detach()
        return self.head(x), {"log_std": self.log_std_parameter, "rnn": rnn}


@register_model("ValueNetworkDepthLSTMGated")
class ValueNetworkDepthLSTMGated(ValueNetworkDepthLSTM):
    """ValueNetworkDepthLSTM with a gated skip path around the LSTM (use with PPO_LSTM_GATED)."""

    def __init__(self, *args, mlp_input_size=5, encoder_layers=(80, 60), lstm_hidden_size=128, **kwargs):
        super().__init__(*args, mlp_input_size=mlp_input_size, encoder_layers=encoder_layers,
                         lstm_hidden_size=lstm_hidden_size, **kwargs)
        self.mix = _MemoryGate(mlp_input_size + encoder_layers[-1], lstm_hidden_size)
        self.last_gate_mean = None

    def compute(self, inputs, role="actor"):
        features = self.core.features(inputs)
        memory, rnn = self.core.memory(features, inputs, self.training)
        x, g = self.mix(features, memory)
        self.last_gate_mean = g.mean().detach()
        return self.head(x), {"rnn": rnn}
