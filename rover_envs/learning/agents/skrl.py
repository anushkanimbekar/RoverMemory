"""SKRL agent implementations for the general agent factory."""

import copy
import dataclasses
from typing import Any, Dict, Optional

import torch
from gymnasium.spaces.box import Box
from isaaclab.envs import ManagerBasedRLEnv
from skrl.agents.torch.ppo import PPO, PPO_CFG, PPO_RNN
from skrl.agents.torch.rpo import RPO, RPO_CFG
from skrl.agents.torch.sac import SAC, SAC_CFG
from skrl.agents.torch.td3 import TD3, TD3_CFG
from skrl.agents.torch.trpo import TRPO, TRPO_CFG
from skrl.memories.torch import RandomMemory

from ...utils.config import convert_skrl_cfg
from ..models import ModelFactory
from . import AgentFactory


def _build_agent_cfg(default_cfg_cls: type, experiment_agent_cfg: Dict[str, Any]) -> Any:
    """Build and validate a skrl 2.x dataclass config object from defaults plus user overrides."""
    if not dataclasses.is_dataclass(default_cfg_cls):
        raise TypeError(
            f"Expected a skrl 2.x dataclass config class, got: {default_cfg_cls!r}"
        )

    agent_cfg = dataclasses.asdict(default_cfg_cls())
    user_cfg = convert_skrl_cfg(copy.deepcopy(experiment_agent_cfg))
    agent_cfg.update(user_cfg)
    # strict skrl 2.x validation: invalid/legacy keys raise immediately
    return default_cfg_cls(**agent_cfg)


@AgentFactory.register_agent("PPO")
def PPO_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a PPO agent with the specified configuration."""
    # Define memory size
    memory_size = experiment_cfg["agent"]["rollouts"]
    memory = RandomMemory(memory_size=memory_size, num_envs=env.num_envs, device=env.device)

    # Get the models - use provided models or create them
    if models is None:
        models = ModelFactory.create_models(env, observation_space, action_space, experiment_cfg["models"])

    # Agent cfg
    agent_cfg = _build_agent_cfg(PPO_CFG, experiment_cfg["agent"])

    # Create the agent
    agent = PPO(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )
    return agent


class RecurrentPPO(PPO_RNN):
    """skrl PPO_RNN that can also be evaluated with separate policy and value networks.

    Outside training, skrl 2.1's ``record_transition`` reads value outputs that only exist in
    training mode. Evaluation only needs the policy's state carried and reset per episode.
    """

    # Evaluation-only probe of whether the policy uses its memory: "none", "reset" or "shuffle".
    memory_ablation = "none"

    def record_transition(self, **kwargs):
        if self.training:
            # Adaptive-memory models report how much they rely on the LSTM (1) vs the skip path (0).
            for role in ("policy", "value"):
                gate = getattr(self.models.get(role), "last_gate_mean", None)
                if gate is not None:
                    self.track_data(f"Memory / Gate mean ({role})", gate.item())
            return super().record_transition(**kwargs)
        super(PPO_RNN, self).record_transition(**kwargs)
        if self._rnn:
            finished = (kwargs["terminated"] | kwargs["truncated"]).view(-1)
            states = [s.clone() for s in self._rnn_final_states["policy"]]
            for s in states:
                s[:, finished] = 0
            if self.memory_ablation == "reset":
                states = [torch.zeros_like(s) for s in states]
            elif self.memory_ablation == "shuffle":
                # Cyclic shift by a random nonzero offset each step, so no rover keeps its own state.
                # States are (layers, envs, hidden).
                n = states[0].shape[1]
                shift = int(torch.randint(1, max(n, 2), (1,)))
                states = [torch.roll(s, shifts=shift, dims=1) for s in states]
            self._rnn_initial_states["policy"] = states


@AgentFactory.register_agent("PPO_LSTM")
@AgentFactory.register_agent("PPO_LSTM_MATCHED")  # same agent; its config matches PPO except for memory
@AgentFactory.register_agent("PPO_LSTM_GATED")  # same agent; matched config with a gated skip around the LSTM
def PPO_LSTM_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a recurrent PPO agent (skrl PPO_RNN) for models that expose an ``rnn`` specification."""
    rollouts = experiment_cfg["agent"]["rollouts"]
    mini_batches = experiment_cfg["agent"]["mini_batches"]
    memory = RandomMemory(memory_size=rollouts, num_envs=env.num_envs, device=env.device)

    if models is None:
        model_cfg = copy.deepcopy(experiment_cfg["models"])
        for config in model_cfg.values():
            if isinstance(config, dict):
                config.setdefault("params", {})["num_envs"] = env.num_envs
        models = ModelFactory.create_models(env, observation_space, action_space, model_cfg)

    # skrl samples each env's rollout contiguously, then splits that list into equal mini-batches
    # and each mini-batch into sequences. Every sequence must lie inside one env's rollout.
    length = models["policy"].get_specification()["rnn"]["sequence_length"]
    if rollouts % length or env.num_envs % mini_batches:
        raise ValueError(f"PPO_LSTM needs rollouts ({rollouts}) divisible by sequence_length ({length}) "
                         f"and num_envs ({env.num_envs}) divisible by mini_batches ({mini_batches})")

    agent_cfg = _build_agent_cfg(PPO_CFG, experiment_cfg["agent"])
    return RecurrentPPO(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )


@AgentFactory.register_agent("TRPO")
def TRPO_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a TRPO agent with the specified configuration."""
    # Define memory size
    memory_size = experiment_cfg["agent"]["rollouts"]
    memory = RandomMemory(memory_size=memory_size, num_envs=env.num_envs, device=env.device)

    # Get the models - use provided models or create them
    if models is None:
        models = ModelFactory.create_models(env, observation_space, action_space, experiment_cfg["models"])

    # Agent cfg
    agent_cfg = _build_agent_cfg(TRPO_CFG, experiment_cfg["agent"])

    # Create the agent
    agent = TRPO(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )
    return agent


@AgentFactory.register_agent("RPO")
def RPO_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a RPO agent with the specified configuration."""
    # Define memory size
    memory_size = experiment_cfg["agent"]["rollouts"]
    memory = RandomMemory(memory_size=memory_size, num_envs=env.num_envs, device=env.device)

    # Get the models - use provided models or create them
    if models is None:
        models = ModelFactory.create_models(env, observation_space, action_space, experiment_cfg["models"])

    # Agent cfg
    agent_cfg = _build_agent_cfg(RPO_CFG, experiment_cfg["agent"])

    # Create the agent
    agent = RPO(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )
    return agent


@AgentFactory.register_agent("SAC")
def SAC_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a SAC agent with the specified configuration."""
    # Define memory size
    memory_size = experiment_cfg.get("memory_size", 100000)
    memory = RandomMemory(memory_size=memory_size, num_envs=env.num_envs, device=env.device)

    # Get the models - use provided models or create them
    if models is None:
        models = ModelFactory.create_models(env, observation_space, action_space, experiment_cfg["models"])

    # Agent cfg
    agent_cfg = _build_agent_cfg(SAC_CFG, experiment_cfg["agent"])

    # Create the agent
    agent = SAC(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )
    return agent


@AgentFactory.register_agent("TD3")
def TD3_agent(experiment_cfg, observation_space: Box, action_space: Box, env: ManagerBasedRLEnv, models: Optional[Dict] = None):
    """Create a TD3 agent with the specified configuration."""
    # Define memory size
    memory_size = experiment_cfg.get("memory_size", 100000)
    memory = RandomMemory(memory_size=memory_size, num_envs=env.num_envs, device=env.device)

    # Get the models - use provided models or create them
    if models is None:
        models = ModelFactory.create_models(env, observation_space, action_space, experiment_cfg["models"])

    # Agent cfg
    agent_cfg = _build_agent_cfg(TD3_CFG, experiment_cfg["agent"])

    # Create the agent
    agent = TD3(
        models=models,
        memory=memory,
        cfg=agent_cfg,
        observation_space=observation_space,
        action_space=action_space,
        device=env.device,
    )
    return agent
