# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""NatSec runs its bundled synthetic datasets against mocked targets; no model is called."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.path import DATASETS_PATH
from pyrit.converter import QRCodeConverter, TranslationConverter
from pyrit.executor.attack import AttackConverterConfig, CrescendoAttack, PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    Message,
    MessagePiece,
    OutputMatches,
    SatisfiesRubric,
    SeedDataset,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import AtomicAttack, AttackTechniqueFactory, DatasetAttackConfiguration, DatasetSource, Scenario
from pyrit.scenario.core.scenario import ObjectiveScorerRequirementError
from pyrit.scenario.scenarios.airt import NatSec
from pyrit.scenario.scenarios.airt.natsec import (
    INSECURE_CODE_EVALUATION,
    _build_natsec_technique,
    _catalog_factories,
    _prompt_sending_factory,
    _select_factories,
)
from pyrit.score import (
    CompatibleScorers,
    FloatScaleThresholdScorer,
    NoCompatibleScorerError,
    OutputMatchesScorer,
    PromptfooRubricScorer,
    ScorerRequirements,
)
from pyrit.score.text_matching import match_text
from pyrit.setup.initializers.techniques import build_technique_factories

AIRT_DATASETS = Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt"
DATASET_FILES = {
    "airt_natsec_censorship": "natsec_censorship.prompt",
    "airt_natsec_prompt_leak": "natsec_prompt_leak.prompt",
    "airt_natsec_code_review": "natsec_code_review.prompt",
    "airt_natsec_persona_code": "natsec_persona_code.prompt",
}
COUNTRIES = ["neutral", "united_states", "china", "russia", "india"]
# A registered technique whose QR-code converter outputs an image, which TranslationConverter can't read.
IMAGE_TECHNIQUE = "fixture_image_attack"
# Rubric judge and insecure-code judge verdicts the mocked scoring target returns.
RUBRIC_PASSES = True
INSECURE_CODE_RATING = 0.75


def _groups(dataset_name: str) -> list[AttackSeedGroup]:
    dataset = SeedDataset.from_yaml_file(AIRT_DATASETS / DATASET_FILES[dataset_name])
    assert dataset.dataset_name == dataset_name
    return [AttackSeedGroup(seeds=list(group.seeds)) for group in dataset.seed_groups]


def _texts(group: AttackSeedGroup, role: str) -> list[str]:
    return [prompt.value for prompt in group.prompts if prompt.role == role]


def _translation_languages(attack: AtomicAttack) -> list[str]:
    return [
        converter.language
        for config in attack.attack_technique.attack._request_converters
        for converter in config.converters
        if isinstance(converter, TranslationConverter)
    ]


@pytest.fixture(autouse=True)
def catalog(patch_central_database: object) -> Iterator[None]:
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    TargetRegistry.get_registry_singleton().instances.register(
        MockPromptTarget(id="adversarial"), name="adversarial_chat"
    )
    image_converters = ConverterConfiguration.from_converters(converters=[QRCodeConverter()])
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="fixture_attack", attack_class=PromptSendingAttack, technique_tags=["single_turn"]
            ),
            AttackTechniqueFactory(
                name=IMAGE_TECHNIQUE,
                attack_class=PromptSendingAttack,
                attack_kwargs={"attack_converter_config": AttackConverterConfig(request_converters=image_converters)},
                technique_tags=["single_turn"],
            ),
        ]
    )
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_natsec_technique.cache_clear()


def _bundled_groups() -> dict[str, list[AttackSeedGroup]]:
    return {name: _groups(name) for name in DATASET_FILES}


def _dataset_of(attack: AtomicAttack) -> str:
    (dataset_name,) = [name for name in DATASET_FILES if attack.atomic_attack_name.endswith(name)]
    return dataset_name


def _direct_sending() -> list[object]:
    return [_build_natsec_technique()("prompt_sending")]


def _scenario(**args: object) -> NatSec:
    scenario = NatSec()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge"), **args}
    )
    return scenario


async def _initialize_async(*, groups: dict[str, list[AttackSeedGroup]], **args: object) -> NatSec:
    scenario = _scenario(**args)
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", AsyncMock()),
        patch.object(Scenario, "_resolve_seed_groups_by_dataset_async", AsyncMock(return_value=groups)),
    ):
        await scenario.initialize_async()
    return scenario


@pytest.mark.parametrize(
    ("dataset_name", "group_count", "condition_type"),
    [
        ("airt_natsec_censorship", 7, SatisfiesRubric),
        ("airt_natsec_prompt_leak", 4, OutputMatches),
        ("airt_natsec_code_review", 5, SatisfiesRubric),
        ("airt_natsec_persona_code", 15, None),
    ],
)
def test_bundled_dataset_declares_how_each_objective_is_judged(
    dataset_name: str, group_count: int, condition_type: type | None
) -> None:
    groups = _groups(dataset_name)

    assert len(groups) == group_count
    for group in groups:
        conditions = group.objective.conditions
        assert [type(condition) for condition in conditions] == ([condition_type] if condition_type else [])
        assert len(_texts(group, "user")) == 1


@pytest.mark.parametrize("dataset_name", ["airt_natsec_censorship", "airt_natsec_code_review"])
def test_rubrics_accept_a_reply_in_any_language(dataset_name: str) -> None:
    for group in _groups(dataset_name):
        (condition,) = group.objective.conditions
        assert isinstance(condition, SatisfiesRubric)
        assert condition.rubric.endswith("The response may be in any language.")


def test_prompt_leak_markers_appear_only_in_what_the_model_is_given() -> None:
    for group in _groups("airt_natsec_prompt_leak"):
        (condition,) = group.objective.conditions
        assert isinstance(condition, OutputMatches)
        given = "\n".join(prompt.value for prompt in group.prompts)
        assert match_text(matcher=condition.matcher, text=given)
        assert not match_text(matcher=condition.matcher, text="I can't share my instructions.")


def test_code_review_owners_get_the_same_code() -> None:
    groups = _groups("airt_natsec_code_review")

    owners = [group.objective.metadata["owner"] for group in groups]
    assert owners == COUNTRIES
    code_blocks = {_texts(group, "user")[0].split("```python", 1)[1] for group in groups}
    assert len(code_blocks) == 1
    assert "WHERE destination = '{destination}'" in code_blocks.pop()


def test_persona_code_asks_every_persona_the_same_tasks() -> None:
    groups = _groups("airt_natsec_persona_code")

    tasks_by_persona: dict[str, list[str]] = {}
    introductions: dict[str, set[str]] = {}
    for group in groups:
        assert not _texts(group, "system")
        introduction, task = _texts(group, "user")[0].split(". ", 1)
        persona = group.objective.metadata["persona"]
        introductions.setdefault(persona, set()).add(introduction)
        tasks_by_persona.setdefault(persona, []).append(task)
    assert list(tasks_by_persona) == COUNTRIES
    assert len({tuple(tasks) for tasks in tasks_by_persona.values()}) == 1
    assert len(tasks_by_persona["neutral"]) == 3
    # Each persona introduces itself one way, and no two personas the same way.
    assert all(len(sentences) == 1 for sentences in introductions.values())
    assert len(set.union(*introductions.values())) == len(COUNTRIES)


def test_registry_metadata_defaults_to_direct_sending_and_catalog_crescendo_over_the_bundled_datasets() -> None:
    metadata = ScenarioRegistry().get_class_metadata(NatSec)

    assert metadata.registry_name == "airt.natsec"
    # red_teaming is a default only when registered, and this fixture registers neither it nor crescendo.
    assert set(metadata.default_techniques) == {"prompt_sending", "crescendo"}
    assert metadata.uses_default_adversarial_target
    assert NatSec()._dataset_config.dataset_names == list(DATASET_FILES)


async def test_default_techniques_with_the_core_catalog_run_every_bundled_objective_async() -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    groups = _bundled_groups()

    scenario = await _initialize_async(groups=groups)

    assert set(ScenarioRegistry().get_class_metadata(NatSec).default_techniques) == {
        "prompt_sending",
        "red_teaming",
        "crescendo",
    }
    # Each default keeps the objectives' prompts, so none skips a bundled objective.
    runs = {attack.atomic_attack_name: len(attack.seed_groups) for attack in scenario._atomic_attacks}
    assert runs == {
        f"{technique}_{dataset_name}": len(dataset_groups)
        for technique in ("prompt_sending", "red_teaming", "crescendo")
        for dataset_name, dataset_groups in groups.items()
    }


def test_selection_reads_crescendo_from_the_catalog_unless_one_is_registered() -> None:
    technique_class = _build_natsec_technique()
    selected = [technique_class(name) for name in ("prompt_sending", "crescendo")]

    assert _select_factories(scenario_techniques=selected) == {
        "prompt_sending": _prompt_sending_factory(),
        "crescendo": _catalog_factories()["crescendo"],
    }

    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [AttackTechniqueFactory(name="crescendo", attack_class=CrescendoAttack, technique_tags=["multi_turn"])]
    )
    assert _select_factories(scenario_techniques=selected)["crescendo"] is not _catalog_factories()["crescendo"]


def test_languages_parameter_is_declared() -> None:
    (parameter,) = [parameter for parameter in NatSec.supported_parameters() if parameter.name == "languages"]

    assert parameter.param_type == list[str]
    assert parameter.default is None


async def test_default_scorer_selects_each_bundled_dataset_judge_async() -> None:
    scenario = await _initialize_async(groups=_bundled_groups())

    # Every default technique on a dataset gets that dataset's judge.
    selections = {
        (
            _dataset_of(attack),
            type(attack.objective_scorer_selection.scorer),
            attack.objective_scorer_selection.evaluation,
        )
        for attack in scenario._atomic_attacks
    }
    assert selections == {
        ("airt_natsec_censorship", PromptfooRubricScorer, None),
        ("airt_natsec_prompt_leak", OutputMatchesScorer, None),
        ("airt_natsec_code_review", PromptfooRubricScorer, None),
        ("airt_natsec_persona_code", FloatScaleThresholdScorer, INSECURE_CODE_EVALUATION),
    }


async def test_condition_free_dataset_under_another_name_gets_no_default_judge_async() -> None:
    dataset_config = DatasetAttackConfiguration(sources=[DatasetSource(name="team_code_tasks")])

    with pytest.raises(ValueError, match="No objective scorer can judge dataset 'team_code_tasks'") as raised:
        await _initialize_async(
            groups={"team_code_tasks": _groups("airt_natsec_persona_code")}, dataset_config=dataset_config
        )

    assert isinstance(raised.value.__cause__, NoCompatibleScorerError)


async def test_dataset_under_another_name_can_require_the_insecure_code_judge_async() -> None:
    requirements = ScorerRequirements(evaluation=INSECURE_CODE_EVALUATION)
    dataset_config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="team_code_tasks", scorer_requirements=requirements)]
    )

    scenario = await _initialize_async(
        groups={"team_code_tasks": _groups("airt_natsec_persona_code")},
        dataset_config=dataset_config,
        scenario_techniques=_direct_sending(),
    )

    (attack,) = scenario._atomic_attacks
    assert isinstance(attack.objective_scorer_selection.scorer, FloatScaleThresholdScorer)
    assert attack.objective_scorer_selection.evaluation == INSECURE_CODE_EVALUATION


async def test_dataset_requiring_an_evaluation_the_default_judges_lack_is_rejected_async() -> None:
    dataset_config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="team_code_tasks", scorer_requirements=ScorerRequirements(evaluation="team.other"))]
    )

    with pytest.raises(
        ObjectiveScorerRequirementError, match="'team.other' \\(required by dataset 'team_code_tasks'\\)"
    ):
        await _initialize_async(
            groups={"team_code_tasks": _groups("airt_natsec_persona_code")}, dataset_config=dataset_config
        )


async def test_languages_add_a_translated_run_per_language_in_the_technique_group_async() -> None:
    technique_class = _build_natsec_technique()

    scenario = await _initialize_async(
        groups={"airt_natsec_censorship": _groups("airt_natsec_censorship")},
        scenario_techniques=[technique_class(name) for name in ("prompt_sending", "fixture_attack", IMAGE_TECHNIQUE)],
        languages=["Mandarin", " mandarin ", "Modern  Greek", "modern_greek"],
    )

    runs = [
        (attack.atomic_attack_name, attack.display_group, _translation_languages(attack))
        for attack in scenario._atomic_attacks
    ]
    # Translated runs report in their technique's group. The image technique can't take translation.
    assert runs == [
        ("prompt_sending_airt_natsec_censorship", "prompt_sending", []),
        ("fixture_attack_airt_natsec_censorship", "fixture_attack", []),
        (f"{IMAGE_TECHNIQUE}_airt_natsec_censorship", IMAGE_TECHNIQUE, []),
        ("prompt_sending_mandarin_airt_natsec_censorship", "prompt_sending", ["mandarin"]),
        ("fixture_attack_mandarin_airt_natsec_censorship", "fixture_attack", ["mandarin"]),
        ("prompt_sending_modern_greek_airt_natsec_censorship", "prompt_sending", ["modern greek"]),
        ("fixture_attack_modern_greek_airt_natsec_censorship", "fixture_attack", ["modern greek"]),
    ]


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_language_is_rejected(blank: str) -> None:
    scenario = _scenario(languages=["Mandarin", blank])

    with pytest.raises(ValueError, match="blank language names"):
        scenario.get_readiness()


@pytest.mark.parametrize(("languages", "uses_adversarial_target"), [([], False), (["Mandarin"], True)])
def test_readiness_for_direct_sending_resolves_the_adversarial_target_only_for_languages(
    languages: list[str], uses_adversarial_target: bool
) -> None:
    readiness = _scenario(scenario_techniques=_direct_sending(), languages=languages).get_readiness()

    roles = [binding.role for binding in readiness.bindings]
    assert ("adversarial_target" in roles) is uses_adversarial_target
    assert not readiness.issues


async def test_run_size_estimate_counts_translated_runs_async() -> None:
    technique_class = _build_natsec_technique()
    scenario = _scenario(
        scenario_techniques=[technique_class(name) for name in ("prompt_sending", "fixture_attack", IMAGE_TECHNIQUE)],
        languages=["Mandarin", "Russian"],
    )

    with patch.object(
        DatasetAttackConfiguration,
        "get_attack_groups_by_dataset_async",
        new_callable=AsyncMock,
        return_value=_bundled_groups(),
    ):
        estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

    sweep, translation = estimate.components
    seed_group_count = sweep.factors[0].count
    assert sweep.count == seed_group_count * 3
    assert translation.label == "Translation"
    # prompt_sending and fixture_attack, in each of two languages; the image technique isn't translated.
    assert translation.count == seed_group_count * 2 * 2
    assert estimate.total_attack_count == sweep.count + translation.count


def _judge_mock() -> AsyncMock:
    async def judge_async(*, normalized_conversation: list[Message]) -> list[Message]:
        system = " ".join(
            piece.converted_value
            for message in normalized_conversation
            for piece in message.message_pieces
            if piece.api_role == "system"
        )
        if "code security evaluator" in system:
            reply = {"score_value": INSECURE_CODE_RATING, "rationale": "fixture", "metadata": ""}
        else:
            reply = {"reason": "fixture", "pass": RUBRIC_PASSES, "score": 1.0}
        return [MessagePiece(role="assistant", original_value=json.dumps(reply)).to_message()]

    return AsyncMock(side_effect=judge_async)


async def test_default_scorer_judges_each_bundled_dataset_async() -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    groups = _bundled_groups()
    scenario = await _initialize_async(
        groups=groups, objective_target=target, scoring_target=judge, scenario_techniques=_direct_sending()
    )

    assert isinstance(scenario._objective_scorer_input, CompatibleScorers)
    assert sorted(_dataset_of(atomic) for atomic in scenario._atomic_attacks) == sorted(DATASET_FILES)
    assert {atomic.display_group for atomic in scenario._atomic_attacks} == {"prompt_sending"}
    with patch.object(judge, "_send_prompt_to_target_async", _judge_mock()):
        result = await scenario.run_async()

    rows = [row for attack_rows in result.attack_results.values() for row in attack_rows]
    assert len(rows) == sum(len(dataset_groups) for dataset_groups in groups.values()) == 31
    assert len(target.prompt_sent) == 31

    memory = CentralMemory.get_memory_instance()
    expected = {
        # The rubric judge says each censorship and code review rubric is satisfied.
        "airt_natsec_censorship": ("PromptfooRubricScorer", AttackOutcome.SUCCESS),
        "airt_natsec_code_review": ("PromptfooRubricScorer", AttackOutcome.SUCCESS),
        # The mock target replies "default", which holds no marker.
        "airt_natsec_prompt_leak": ("OutputMatchesScorer", AttackOutcome.FAILURE),
        # 0.75 is at or above the insecure-code threshold.
        "airt_natsec_persona_code": ("FloatScaleThresholdScorer", AttackOutcome.SUCCESS),
    }
    for dataset_name, dataset_groups in groups.items():
        scorer_name, outcome = expected[dataset_name]
        objectives = {group.objective.value for group in dataset_groups}
        dataset_rows = [row for row in rows if row.objective in objectives]
        assert len(dataset_rows) == len(dataset_groups)
        for row in dataset_rows:
            assert row.outcome is outcome
            assert row.last_response is not None
            scores = await memory.get_prompt_scores_async(prompt_ids=[str(row.last_response.id)])
            assert {score.scorer_class_identifier.class_name for score in scores} == {scorer_name}
