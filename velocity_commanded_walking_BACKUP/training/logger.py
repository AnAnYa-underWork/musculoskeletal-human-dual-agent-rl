"""Structured CSV, JSON, and TensorBoard training logger."""

import csv
import json
import os
from typing import Any, Dict, List
from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    """Records per-update PPO metrics, per-episode summaries, and TensorBoard scalars."""

    def __init__(self, log_dir: str) -> None:
        self.log_dir = os.path.abspath(log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        self.tb_dir = os.path.join(self.log_dir, "tensorboard")
        self.writer = SummaryWriter(log_dir=self.tb_dir)

        self.update_csv_path = os.path.join(self.log_dir, "training_metrics.csv")
        self.episode_csv_path = os.path.join(self.log_dir, "episode_metrics.csv")
        self._update_header_written = os.path.exists(self.update_csv_path) and os.path.getsize(self.update_csv_path) > 0
        self._episode_header_written = os.path.exists(self.episode_csv_path) and os.path.getsize(self.episode_csv_path) > 0
        self._update_fields: List[str] = []
        self._episode_fields: List[str] = []

    def log_update(self, row: Dict[str, Any], step: int) -> None:
        for k, v in row.items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(f"train/{k}", float(v), step)
        if not self._update_header_written:
            self._update_fields = list(row.keys())
            with open(self.update_csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._update_fields)
                w.writeheader()
                w.writerow(row)
            self._update_header_written = True
        else:
            if not self._update_fields:
                with open(self.update_csv_path, "r", encoding="utf-8") as f:
                    self._update_fields = next(csv.reader(f))
            with open(self.update_csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._update_fields, extrasaction="ignore")
                w.writerow(row)

    def log_episode(self, row: Dict[str, Any], step: int) -> None:
        for k in ["episode_reward", "episode_length", "vel_mae", "mean_vx", "command_velocity", "mean_muscle_act"]:
            if k in row and isinstance(row[k], (int, float)):
                self.writer.add_scalar(f"episode/{k}", float(row[k]), step)
        if not self._episode_header_written:
            self._episode_fields = list(row.keys())
            with open(self.episode_csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._episode_fields)
                w.writeheader()
                w.writerow(row)
            self._episode_header_written = True
        else:
            if not self._episode_fields:
                with open(self.episode_csv_path, "r", encoding="utf-8") as f:
                    self._episode_fields = next(csv.reader(f))
            with open(self.episode_csv_path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self._episode_fields, extrasaction="ignore")
                w.writerow(row)

    def save_summary(self, summary: Dict[str, Any]) -> str:
        path = os.path.join(self.log_dir, "training_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return path

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()
