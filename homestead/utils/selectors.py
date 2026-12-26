"""Resolve module selections to concrete indices or keys.

Module list selectors accept exact indices and slices. Module dictionary
selectors accept exact keys and compiled regular expressions.
"""

import re
from collections.abc import Collection, Mapping

type ModuleListSelector = int | slice
type ModuleDictSelector = str | re.Pattern[str]


def resolve_module_list_selectors[Value](
    selections: Mapping[ModuleListSelector, Value], num_layers: int
) -> dict[int, Value]:
    """Expand exact indices and slices against a module list's positions."""
    positions = range(num_layers)
    resolved: dict[int, Value] = {}
    for selector, value in selections.items():
        if isinstance(selector, slice):
            indices = positions[selector]
        else:
            if selector not in positions:
                raise ValueError(f"Layer index {selector} is out of range.")
            indices = (selector,)
        for index in indices:
            if index in resolved:
                raise ValueError(f"Multiple selectors match layer {index}.")
            resolved[index] = value
    return resolved


def resolve_module_dict_selectors[Value](
    selections: Mapping[ModuleDictSelector, Value], keys: Collection[str]
) -> dict[str, Value]:
    """Expand exact keys and compiled regexes against a module dictionary's keys."""
    resolved: dict[str, Value] = {}
    for selector, value in selections.items():
        if isinstance(selector, str):
            if selector not in keys:
                raise ValueError(f"Unknown module key {selector!r}.")
            matches = (selector,)
        else:
            matches = tuple(key for key in keys if selector.fullmatch(key))
        for key in matches:
            if key in resolved:
                raise ValueError(f"Multiple selectors match module key {key!r}.")
            resolved[key] = value
    return resolved
