import json
from pathlib import Path

import pytest

from deep_method_critic.models import StudyDesign

EX = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def flawed():
    return StudyDesign.from_dict(json.loads((EX / "checkout_survey.json").read_text()))


@pytest.fixture
def usability():
    return StudyDesign.from_dict(json.loads((EX / "usability_generalize.json").read_text()))


@pytest.fixture
def clean():
    return StudyDesign.from_dict(json.loads((EX / "clean_diary.json").read_text()))


@pytest.fixture
def minimal():
    return StudyDesign(title="Bare study")
