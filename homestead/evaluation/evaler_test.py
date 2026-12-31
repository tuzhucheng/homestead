from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from configgle import InlineConfig

from homestead.evaluation.evaler import Evaler


@dataclass(frozen=True)
class ChoiceObservation:
    gold_choice: int
    choice_mean_losses: tuple[float, ...]


class FakeScorer:
    def __init__(self):
        self.calls: list[list[int]] = []
        self.observations = [
            ChoiceObservation(0, (1.0, 2.0)),
            ChoiceObservation(1, (1.0, 2.0)),
            ChoiceObservation(0, (3.0, 4.0)),
            ChoiceObservation(1, (1.0, 4.0)),
        ]

    def score(self, batch: Sequence[int]) -> list[ChoiceObservation]:
        self.calls.append(list(batch))
        return [self.observations[index] for index in batch]


class ChoiceAccuracy:
    def __init__(self):
        self.correct = 0
        self.total = 0

    def update(self, observations: Sequence[ChoiceObservation]):
        for observation in observations:
            losses = observation.choice_mean_losses
            prediction = min(range(len(losses)), key=losses.__getitem__)
            self.correct += prediction == observation.gold_choice
        self.total += len(observations)

    def compute(self) -> float:
        return self.correct / self.total


class MeanGoldChoiceLoss:
    def __init__(self):
        self.loss_sum = 0.0
        self.total = 0

    def update(self, observations: Sequence[ChoiceObservation]):
        self.loss_sum += sum(
            observation.choice_mean_losses[observation.gold_choice]
            for observation in observations
        )
        self.total += len(observations)

    def compute(self) -> float:
        return self.loss_sum / self.total


def test_evaler_shares_scoring_across_metrics_and_starts_each_run_fresh():
    scorer = FakeScorer()
    evaler = Evaler.Config[int, ChoiceObservation](
        scorer=InlineConfig(lambda: scorer),
        metrics={
            "accuracy": InlineConfig(ChoiceAccuracy),
            "gold_choice_loss": InlineConfig(MeanGoldChoiceLoss),
        },
    ).make()

    assert evaler.run(iter(([0, 1, 2], [3]))) == {
        "accuracy": 0.5,
        "gold_choice_loss": 2.5,
    }
    assert scorer.calls == [[0, 1, 2], [3]]
    assert evaler.run([[0]]) == {"accuracy": 1.0, "gold_choice_loss": 1.0}
    assert scorer.calls == [[0, 1, 2], [3], [0]]


def test_evaler_rejects_missing_observations():
    class EmptyScorer:
        def score(self, batch: Sequence[int]) -> list[ChoiceObservation]:
            return []

    evaler = Evaler.Config[int, ChoiceObservation](
        scorer=InlineConfig(EmptyScorer),
        metrics={"accuracy": InlineConfig(ChoiceAccuracy)},
    ).make()

    with pytest.raises(ValueError, match="one observation per example"):
        evaler.run([[0]])
