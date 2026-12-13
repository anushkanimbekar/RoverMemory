"""Periodic deterministic validation on reserved obstacle routes, sharing one simulator."""
import csv
import json
import math
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import tqdm
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import ScopedTimer

from rover_envs.utils.episode_metrics import outcome_code, summarize


def wilson_interval(successes, trials, z=1.96):
    """95% Wilson score interval for a success rate, in percent."""
    if trials == 0:
        return 0.0, 100.0
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


class ValidationTrainer(SequentialTrainer):
    def __init__(self, *, metrics, interval, log_dir, smoothing=5, **kwargs):
        super().__init__(**kwargs)
        self.metrics = metrics
        self.interval = interval
        self.next_validation = interval
        self.log_dir = Path(log_dir)
        self.terrain = metrics.base.scene.terrain
        self.first_pair = self.terrain.training_pair_count
        n = metrics.base.num_envs
        if len(self.terrain.obstacle_pairs) != self.first_pair + n:
            raise ValueError(f"Expected {self.first_pair} training + {n} validation pairs, "
                             f"got {len(self.terrain.obstacle_pairs)}; set terrain.validation_pair_count = num_envs")
        self.terrain.validation_pair_ids = torch.arange(self.first_pair, self.first_pair + n, device=metrics.base.device)
        # One check is only num_envs episodes; also report a rolling mean over recent checks.
        self.history = deque(maxlen=smoothing)
        self.best_smoothed_success = -1.0
        self.pair_history = {}
        generator = torch.Generator(device=metrics.base.device).manual_seed(8128)
        self.terrain.validation_yaws = torch.rand(n, generator=generator, device=metrics.base.device) * 2 * torch.pi
        self.terrain.validation_heading_fractions = torch.rand(n, generator=generator, device=metrics.base.device)
        self.terrain.validation_mode = False
        np.savez_compressed(self.log_dir / 'validation_scenarios.npz',
            pairs=self.terrain.obstacle_pairs[self.first_pair:].cpu().numpy(),
            yaws=self.terrain.validation_yaws.cpu().numpy(),
            goal_heading_fractions=self.terrain.validation_heading_fractions.cpu().numpy())
        self.interrupted = 0

    def validate(self, timestep):
        """One episode per reserved route; no transitions or updates go to PPO."""
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        self.agents.enable_training_mode(False)
        self.agents.enable_models_training_mode(False)
        self.terrain.validation_mode = True
        self.metrics.validation_rows = []
        self.metrics.validation_seen.clear()
        try:
            random.seed(8128); np.random.seed(8128); torch.manual_seed(8128)
            observations, _ = self.env.reset()
            states = self.env.state()
            self._reset_memory()
            with torch.no_grad():
                for _ in range(int(self.metrics.base.max_episode_length) + 2):
                    actions, outputs = self.agents.act(observations, states,
                        timestep=max(timestep, self.agents.cfg.random_timesteps), timesteps=self.cfg.timesteps)
                    if 'mean_actions' not in outputs:
                        raise RuntimeError('Validation requires deterministic mean_actions')
                    observations, _, terminated, truncated, _ = self.env.step(outputs['mean_actions'])
                    states = self.env.state()
                    self._advance_memory(terminated, truncated)
                    if len(self.metrics.validation_seen) == self.env.num_envs:
                        break
            rows = self.metrics.validation_rows
            if len(rows) != self.env.num_envs:
                raise RuntimeError('Validation did not finish every reserved scenario')
            summary = summarize(rows)
            for key, value in summary.items():
                self.metrics.writer.add_scalar('Validation/' + key, value, timestep + 1)
            low, high = wilson_interval(sum(r['success'] for r in rows), len(rows))
            self.metrics.writer.add_scalar('Validation/Success_rate_ci95_low_pct', low, timestep + 1)
            self.metrics.writer.add_scalar('Validation/Success_rate_ci95_high_pct', high, timestep + 1)
            self.history.append(summary)
            smoothed = {key: float(np.mean([h[key] for h in self.history if key in h]))
                        for key in summary if key.endswith('_rate_pct')}
            for key, value in smoothed.items():
                self.metrics.writer.add_scalar('Validation_smoothed/' + key, value, timestep + 1)
            self.metrics.writer.add_scalar('Validation_smoothed/Checks_averaged', len(self.history), timestep + 1)
            # Keep the checkpoint with the best rolling success once the window is full.
            if len(self.history) == self.history.maxlen and smoothed['Success_rate_pct'] > self.best_smoothed_success:
                self.best_smoothed_success = smoothed['Success_rate_pct']
                directory = Path(getattr(self.agents, 'experiment_dir', self.log_dir)) / 'checkpoints'
                directory.mkdir(parents=True, exist_ok=True)
                self.agents.save(str(directory / 'best_validation_agent.pt'))
                print(f"[VALIDATION] new best smoothed success {self.best_smoothed_success:.1f}% "
                      f"(last {len(self.history)} checks); saved best_validation_agent.pt", flush=True)
            self.metrics.writer.add_scalar('Validation/Training_episodes', self.metrics.total, timestep + 1)
            self.metrics.writer.add_scalar('Navigation/Interrupted_episodes', self.interrupted, timestep + 1)
            self.metrics.writer.flush()
            self._track_pairs(rows, timestep + 1)
            with (self.log_dir / 'validation_episodes.jsonl').open('a') as stream:
                for row in rows:
                    stream.write(json.dumps(dict(row, training_step=timestep+1, pair_id=self.first_pair+row['env_id'])) + '\n')
            print(f"[VALIDATION] step={timestep+1} training_episodes={self.metrics.total} {summary} "
                  f"success_ci95=[{low:.1f}, {high:.1f}] smoothed={smoothed}", flush=True)
        finally:
            # Every training episode restarts after validation, so recurrent memory starts empty too.
            self._reset_memory()
            self.metrics.validation_rows = None
            self.terrain.validation_mode = False
            random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state_all(rng[3])
            self.agents.enable_training_mode(True)
        self.next_validation = self.metrics.total + self.interval
        return self.env.reset()

    def _reset_memory(self):
        """Zero a recurrent agent's carried state; no-op for feedforward agents."""
        if getattr(self.agents, '_rnn', False) is True:
            for role in ('policy', 'value'):
                self.agents._rnn_initial_states[role] = [torch.zeros_like(s) for s in self.agents._rnn_initial_states[role]]

    def _advance_memory(self, terminated, truncated):
        """Carry the policy's recurrent state to the next step (training does this in record_transition)."""
        if getattr(self.agents, '_rnn', False) is not True:
            return
        finished = (terminated | truncated).view(-1)
        final = [s.clone() for s in self.agents._rnn_final_states['policy']]
        for s in final:
            s[:, finished] = 0
        self.agents._rnn_initial_states['policy'] = final

    def _track_pairs(self, rows, step):
        """Per-pair outcome history across checks: which reserved routes are never or always solved."""
        for row in rows:
            entry = self.pair_history.setdefault(self.first_pair + row['env_id'],
                                                 dict(detour_ratio=row.get('detour_ratio'), outcomes=''))
            entry['outcomes'] += outcome_code(row)
        recent = self.history.maxlen
        never = sum('S' not in e['outcomes'][-recent:] for e in self.pair_history.values())
        always = sum(set(e['outcomes'][-recent:]) == {'S'} for e in self.pair_history.values())
        self.metrics.writer.add_scalar('Validation/Pairs_never_solved_recent', never, step)
        self.metrics.writer.add_scalar('Validation/Pairs_always_solved_recent', always, step)
        with (self.log_dir / 'validation_pairs.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pair_id', 'detour_ratio', 'checks', 'successes', 'success_rate_pct',
                             f'last_{recent}', 'all_outcomes'])
            for pair, e in sorted(self.pair_history.items()):
                o = e['outcomes']
                writer.writerow([pair, f"{e['detour_ratio']:.3f}" if e['detour_ratio'] else '', len(o), o.count('S'),
                                 f"{100 * o.count('S') / len(o):.1f}", o[-recent:], o])

    def train(self) -> None:
        """Train a single/multi-agent.

        This method executes the following steps in loop:

        - Pre-interaction
        - Compute actions
        - Interact with the environments
        - Render environments
        - Record transitions
        - Post-interaction
        - Reset environments

        :raises AssertionError: If the method is called in a simultaneous agents setup.
        """
        assert self.num_simultaneous_agents == 1, (
            "This method is not allowed for simultaneous agents. "
            "Inherit from `Trainer` and reimplement the `.train()` method instead."
        )

        self.agents.enable_training_mode(True)
        # reset the environments
        observations, infos = self.env.reset()
        states = self.env.state()

        for timestep in tqdm.tqdm(range(self.cfg.timesteps), disable=self.cfg.disable_progressbar, file=sys.stdout):

            # pre-interaction
            self.agents.pre_interaction(timestep=timestep, timesteps=self.cfg.timesteps)

            with torch.no_grad():
                # compute actions
                with ScopedTimer() as timer:
                    actions, outputs = self.agents.act(
                        observations, states, timestep=timestep, timesteps=self.cfg.timesteps
                    )
                    self.agents.track_data("Stats / Inference time (ms)", timer.elapsed_time_ms)

                # step the environments
                with ScopedTimer() as timer:
                    next_observations, rewards, terminated, truncated, infos = self.env.step(actions)
                    next_states = self.env.state()
                    self.agents.track_data("Stats / Env stepping time (ms)", timer.elapsed_time_ms)

                # render the environments
                if not self.cfg.headless and not timestep % self.cfg.render_interval:
                    self.env.render()

                validate_now = (self.metrics.total >= self.next_validation
                                and (self.agents._rollout + 1) % self.agents.cfg.rollouts == 0)
                if validate_now:
                    # Explicit truncation lets PPO bootstrap unfinished episodes before reset.
                    self.interrupted += int((~(terminated | truncated)).sum().item())
                    truncated = truncated | ~terminated

                # record the environments' transitions
                self.agents.record_transition(
                    observations=observations,
                    states=states,
                    actions=actions,
                    rewards=rewards,
                    next_observations=next_observations,
                    next_states=next_states,
                    terminated=terminated,
                    truncated=truncated,
                    infos=infos,
                    timestep=timestep,
                    timesteps=self.cfg.timesteps,
                )

                # log environment info
                if self.cfg.environment_info in infos:
                    for k, v in infos[self.cfg.environment_info].items():
                        if isinstance(v, torch.Tensor) and v.numel() == 1:
                            self.agents.track_data(k if "/" in k else f"Info / {k}", v.item())

            # post-interaction
            self.agents.post_interaction(timestep=timestep, timesteps=self.cfg.timesteps)

            if validate_now:
                observations, infos = self.validate(timestep)
                states = self.env.state()
                continue

            # reset environments
            # - parallel/vectorized environments (single or multi-agent)
            if self.env.num_envs > 1:
                observations = next_observations
                states = next_states
            # - single environment
            else:
                # check condition to reset
                # - multi-agent
                if self.env.num_agents > 1:
                    should_reset = not self.env.agents
                # - single-agent
                else:
                    should_reset = terminated.any() or truncated.any()
                # explicit reset
                if should_reset:
                    with torch.no_grad():
                        observations, infos = self.env.reset()
                        states = self.env.state()
                else:
                    observations = next_observations
                    states = next_states

