"""Evaluate batches with shared scoring and independent metric state."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from configgle import Fig, Makeable


class BatchScorer[Example, Observation](Protocol):
    """Score a batch of examples, producing one observation per example in order."""

    def score(self, batch: Sequence[Example]) -> Sequence[Observation]: ...


class MetricAccumulator[Observation](Protocol):
    """Aggregate observations for one evaluation run."""

    def update(self, observations: Sequence[Observation]) -> None:
        """Update metric state using a shared batch of observations."""
        ...

    def compute(self) -> float:
        """Return the aggregated metric for the run."""
        ...


class Evaler[Example, Observation]:
    """Score each batch once and share its observations with all metrics."""

    class Config[E, O](Fig["Evaler[E, O]"]):
        scorer: Makeable[BatchScorer[E, O]]
        metrics: Mapping[str, Makeable[MetricAccumulator[O]]]

    def __init__(self, config: Config[Example, Observation]):
        self.config = config
        self.scorer = config.scorer.make()

    def run(self, batches: Iterable[Sequence[Example]]) -> dict[str, float]:
        """Evaluate batches with fresh metric state."""
        metrics = {name: config.make() for name, config in self.config.metrics.items()}
        for batch in batches:
            observations = self.scorer.score(batch)
            if len(observations) != len(batch):
                raise ValueError("The scorer must return one observation per example.")
            for metric in metrics.values():
                metric.update(observations)
        return {name: metric.compute() for name, metric in metrics.items()}
