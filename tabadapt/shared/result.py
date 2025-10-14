import builtins
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from tabadapt.shared.helpers import is_json_serializable


@dataclass
class SampleResult:
    score: float
    train_time: float

    @classmethod
    def from_json(cls, data: dict) -> "SampleResult":
        return SampleResult(
            score=data["score"],
            train_time=data["train_time"],
        )

    def to_json(self) -> dict:
        return {
            "score": self.score,
            "train_time": self.train_time,
        }


@dataclass
class Result:
    model_name: str
    samples: int
    estimator: str
    train_time: float
    models: list[tuple[str, dict[str, Any]]]
    results: dict[str, list[SampleResult]] = field(
        default_factory=lambda: defaultdict(list)
    )

    @classmethod
    def from_json(cls, file_path: str | Path) -> Optional["Result"]:
        if isinstance(file_path, str):
            file_path = Path(file_path)
        try:
            with open(file_path, "r") as f:
                data = json.load(f)
                return Result(
                    model_name=data["model_name"],
                    samples=data["samples"],
                    estimator=data["estimator"],
                    train_time=data.get("train_time", -1.0),
                    models=data["models"],
                    results={
                        k: [SampleResult.from_json(data=res) for res in v]
                        for k, v in data["results"].items()
                    },
                )
        except Exception as e:
            print(f"Error trying to create Result object from JSON: {e}")
            return None

    def to_json(self, file_path: str | Path, save: bool = True) -> dict:
        if isinstance(file_path, str):
            file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        builtin_types: set[type] = {
            getattr(builtins, d)
            for d in dir(builtins)
            if isinstance(getattr(builtins, d), type)
        }
        models_list: list[tuple[str, dict[str, Any]]] = []
        for model, args in self.models:
            model_dict: dict = {}
            for k, v in args.items():
                v_type: type = type(v)
                if v_type not in builtin_types:
                    v = v_type.__name__
                model_dict[k] = v
            models_list.append((model, model_dict))
        result_data: dict = {
            k: [r.to_json() for r in v] for k, v in self.results.items()
        }
        data: dict = {
            "model_name": self.model_name,
            "samples": self.samples,
            "estimator": self.estimator,
            "train_time": self.train_time,
            "models": models_list,
            "results": result_data,
        }
        try:
            if save and is_json_serializable(data):
                with open(file_path, "w") as f:
                    json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error trying to save Result JSON: {e}")
        finally:
            return data

    def add_result(self, model: str, score: float, train_time: float):
        self.results[model].append(SampleResult(score, train_time))

    def get_scores(self, model_name: str, percentage: bool = False) -> np.ndarray:
        result_list: list[SampleResult] = self.results[model_name]
        return np.array([r.score for r in result_list])

    def get_all_scores(self, use_dm: bool = False) -> list[float]:
        return [
            abs((r.score * 100) - 50) if use_dm else r.score
            for result_list in self.results.values()
            for r in result_list
        ]

    def get_mean_std_score(
        self,
        skip_clfs: Optional[list[str]] = None,
        use_dm: bool = False,
        use_ld: bool = False,
        normalize: bool = False,
    ) -> tuple[float, float]:
        skip_clfs = skip_clfs or []

        if use_dm:
            avg_scores: list[float] = [
                np.absolute(
                    np.mean(np.array([r.score for r in self.results[model_name]])) * 100
                    - 50
                )
                / (50 if normalize else 1)
                for model_name in self.results
                if model_name not in skip_clfs
            ]
        else:
            avg_scores: list[float] = []
            for model_name in self.results:
                if model_name in skip_clfs:
                    continue
                avg_scores.extend([r.score for r in self.results[model_name]])

        score_arr: np.ndarray = np.array(avg_scores)
        if use_ld:
            score_arr *= 100.0
        return np.mean(score_arr), np.std(score_arr)

    def get_train_times(self, model_name: str) -> np.ndarray:
        result_list: list[SampleResult] = self.results[model_name]
        return np.array([r.train_time for r in result_list])

    def print_summary(
        self,
        percentage: bool = False,
        show_avg: bool = True,
        subtract: int = 0,
        normalize: bool = False,
    ) -> str:
        estimator: str = self.estimator.upper()
        avg_header: str = f"Avg {estimator}"
        std_header: str = f"Std {estimator}"
        print(
            f"{'Algorithm':<25}{avg_header:<10}{std_header:<10}{'Train Time (s)':<15}"
        )
        means = np.empty(len(self.results))
        stds = np.empty(len(self.results))
        for i, (model_name, sample_results) in enumerate(self.results.items()):
            scores: np.ndarray = self.get_scores(model_name=model_name)
            train_times: np.ndarray = self.get_train_times(model_name=model_name)

            avg = np.mean(scores)
            std = np.std(scores)
            if percentage:
                avg *= 100
                std *= 100
            avg -= subtract
            avg = abs(avg)
            if normalize:
                avg /= subtract

            means[i] = avg
            stds[i] = avg

            avg_str = f"{avg:.2f}"
            std_str = f"{std:.2f}"
            avg_time: str = f"{np.mean(train_times):.2f} +- {np.std(train_times):.2f}"
            print(f"{model_name:<25}{avg_str:<10}{std_str:<10}{avg_time:<15}")

        res = ""
        if show_avg:
            overall_avg = np.mean(means)
            overall_std = np.std(stds)
            res = (
                f"{overall_avg:.2f} +- {overall_std:.2f}"
                f"\t{overall_avg:.2f}$\pm${overall_std:.2f}"  # noqa: W605, E501 -> '\p' is part of a custom LaTeX command and thus valid
            )
            print(f"{'':<25}{res}")
        return res

    def get_summary(
        self,
        percentage: bool = False,
        show_avg: bool = True,
        subtract: int = 0,
        avg_only: bool = False,
        normalize: bool = False,
    ) -> str:
        estimator: str = self.estimator.upper()
        avg_header: str = f"Avg {estimator}"
        std_header: str = f"Std {estimator}"
        res: str = (
            f"{'Algorithm':<25}{avg_header:<10}{std_header:<10}{'Train Time (s)':<15}\n"
        )
        means = np.empty(len(self.results))
        stds = np.empty(len(self.results))
        for i, (model_name, sample_results) in enumerate(self.results.items()):
            scores: np.ndarray = self.get_scores(model_name=model_name)
            train_times: np.ndarray = self.get_train_times(model_name=model_name)

            if percentage:
                scores = scores * 100
            scores = np.absolute(scores - subtract)
            if normalize:
                scores = scores / subtract

            avg = np.mean(scores)
            std = np.std(scores)

            means[i] = avg
            stds[i] = std

            avg_str = f"{avg:.2f}"
            std_str = f"{std:.2f}"
            avg_time: str = f"{np.mean(train_times):.2f} +- {np.std(train_times):.2f}"
            res += f"{model_name:<25}{avg_str:<10}{std_str:<10}{avg_time:<15}\n"

        if show_avg:
            overall_avg = np.mean(means)
            overall_std = np.std(stds)

            avg_str = (
                f"{overall_avg:.2f} +- {overall_std:.2f}"
                f"\t\\ts{{{overall_avg:.2f}}}{{{overall_std:.2f}}}"
            )

            if avg_only:
                res = avg_str
            else:
                res += f"{avg_str}\n"
        return res
