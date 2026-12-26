import re

import pytest

from homestead.utils.selectors import (
    resolve_module_dict_selectors,
    resolve_module_list_selectors,
)


def test_module_list_selectors_expand_slices_and_exact_indices():
    assert resolve_module_list_selectors(
        selections={slice(None, None, -2): "alternating", 0: "first"}, num_layers=4
    ) == {3: "alternating", 1: "alternating", 0: "first"}


def test_module_dict_selectors_use_exact_keys_and_full_regex_matches():
    assert resolve_module_dict_selectors(
        selections={re.compile(r"expert_[01]"): "expert", "head": "output"},
        keys=["expert_0", "expert_1", "expert_10", "head"],
    ) == {"expert_0": "expert", "expert_1": "expert", "head": "output"}


def test_module_selectors_reject_overlap():
    with pytest.raises(ValueError, match="Multiple selectors match layer 1"):
        resolve_module_list_selectors(selections={slice(None): 1, 1: 2}, num_layers=2)
    with pytest.raises(ValueError, match="Multiple selectors match module key 'head'"):
        resolve_module_dict_selectors(
            selections={re.compile(r".*"): 1, "head": 2}, keys=["head"]
        )
