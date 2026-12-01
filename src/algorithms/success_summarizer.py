# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Horizon Robotics and Hobot Contributors. All Rights Reserved.
# Modified for Scale VLA RL.

from collections import defaultdict

from absl import logging
import torch

import alf
from alf.data_structures import TimeStep

from src.environment.instructions import UTF8Encoder


@alf.configurable
class SuccessSummarizer:
    """Report episode success statistics and example rollout videos."""

    def __init__(self, record_videos: bool = True):
        self._record_videos = record_videos
        self._episode_steps = None
        self._first_success_steps = None
        self._episodes = defaultdict(list)
        self._frames = []
        self._videos = {}

    def _observe_frames(self, rgb, first):
        if not self._frames:
            self._frames = [None] * len(rgb)
        for index, (frame, is_first) in enumerate(zip(rgb, first.tolist())):
            if is_first:
                self._frames[index] = []
            frames = self._frames[index]
            if frames is not None:
                # Keep half-resolution frames on the CPU, one per action chunk.
                frame = frame[:, ::2, ::2]
                frames.append(frame.clone(memory_format=torch.contiguous_format))

    def observe(self, time_step: TimeStep):
        if "success" not in time_step.env_info:
            return

        if self._episode_steps is None:
            self._episode_steps = torch.zeros_like(time_step.step_type)
            self._first_success_steps = torch.zeros_like(time_step.step_type)

        first = time_step.is_first()
        self._episode_steps += 1
        self._episode_steps[first] = 0
        self._first_success_steps[first] = 0
        if self._record_videos and "rgb" in time_step.observation:
            self._observe_frames(time_step.observation["rgb"], first)

        # The instantaneous success is the reward. env_info["success"] is
        # latched across the episode for ALF's default episode metric.
        success = time_step.reward > 0
        first_success = success & ~first & (self._first_success_steps == 0)
        self._first_success_steps[first_success] = self._episode_steps[first_success]

        last = time_step.is_last()
        if not last.any():
            return

        instructions = UTF8Encoder.decode(time_step.observation["instrs"][last])
        tasks = [instruction.replace(" ", "_") for instruction in instructions]
        if "scene_id" in time_step.env_info:
            scene_ids = time_step.env_info["scene_id"][last].tolist()
            tasks = [f"scene_{scene_id:04d}/{task}"
                     for scene_id, task in zip(scene_ids, tasks)]

        first_steps = self._first_success_steps[last].tolist()
        indices = last.nonzero(as_tuple=True)[0].tolist()
        finished = zip(indices, tasks, success[last].tolist(), first_steps)
        for index, task, succeeded, first_step in finished:
            self._episodes[task].append((succeeded, first_step))
            if self._frames and self._frames[index]:
                outcome = "success_traj" if succeeded else "failure_traj"
                self._videos.setdefault((outcome, task), self._frames[index])
                self._frames[index] = None
        return tasks

    @staticmethod
    def _metrics(episodes):
        success, first_steps = zip(*episodes)
        metrics = {"success": sum(success) / len(success)}
        first_steps = [step for step in first_steps if step > 0]
        if first_steps:
            metrics["average_first_success_step"] = sum(first_steps) / len(first_steps)
        return metrics

    def _episode_groups(self, tasks):
        yield "all", [episode for episodes in self._episodes.values()
                      for episode in episodes]
        for task in tasks:
            yield task, self._episodes[task]

    def log_summaries(self, tasks):
        """Print cumulative play results when new episodes finish."""
        for group, episodes in self._episode_groups(dict.fromkeys(tasks)):
            metrics = self._metrics(episodes)
            metrics_text = " ".join(f"{name}={value:.4f}"
                                    for name, value in metrics.items())
            logging.info("success_metrics/%s %s episodes=%d", group,
                         metrics_text, len(episodes))

    def gen_summaries(self):
        if not self._episodes:
            return

        with alf.summary.scope("success_metrics"):
            for group, episodes in self._episode_groups(self._episodes):
                with alf.summary.scope(group):
                    for name, value in self._metrics(episodes).items():
                        alf.summary.scalar(name, value)
            for (outcome, task), frames in self._videos.items():
                alf.summary.video(f"{outcome}/{task}",
                                  torch.stack(frames).unsqueeze(0), fps=5)
        self._episodes.clear()
        self._videos.clear()
