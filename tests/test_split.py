"""Checks for step 3 (base patient split). Run: python3 -m pytest tests/ -q"""
import os

import pandas as pd
import pytest

from src.config import load_config
from src.split import make_base_split

CFG = load_config()
SPLIT_PATH = os.path.join(CFG["paths"]["manifests"], "base_split.csv")


@pytest.fixture(scope="module")
def split():
    return make_base_split()


def test_every_patient_in_exactly_one_role(split):
    assert split.patient_id.is_unique


def test_only_imaged_patients(split):
    index = pd.read_csv(CFG["paths"]["dicom_index"])
    assert set(split.patient_id) <= set(index.patient_id)


def test_reference_and_target_disjoint(split):
    ref = set(split.loc[split.pool == "reference", "patient_id"])
    tgt = set(split.loc[split.pool == "target", "patient_id"])
    assert ref.isdisjoint(tgt)


def test_reference_roles_disjoint(split):
    roles = {r: set(split.loc[split.role == r, "patient_id"]) for r in ["ref_train", "ref_val", "ref_test"]}
    names = list(roles)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert roles[names[i]].isdisjoint(roles[names[j]]), (names[i], names[j])


def test_split_is_reproducible(split):
    again = make_base_split()
    pd.testing.assert_frame_equal(split.reset_index(drop=True), again.reset_index(drop=True))


def test_class_mix_matches_between_pools(split):
    mix = pd.crosstab(split.pool, split.label, normalize="index")
    assert (mix.loc["reference"] - mix.loc["target"]).abs().max() < 0.02
