"""Match a rule's selection fields against one sample event: endswith and contains only."""


def matches(selection: dict, event: dict) -> bool:
    for key, expected in selection.items():
        field, _, modifier = key.partition("|")
        value = str(event.get(field, ""))
        if modifier == "endswith" and not value.endswith(expected):
            return False
        if modifier == "contains" and expected not in value:
            return False
    return True
