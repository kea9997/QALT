"""Muse Glimmer 1.5 effort values shared by the API, dashboard and CLI."""

EFFORTS = ("low", "medium", "high", "xhigh")
DEFAULT_EFFORT = "xhigh"
DEFAULT_LIMIT = 8192
MAX_LIMIT = 131072


def resolve_effort(request):
    """An explicit OpenAI effort takes priority over compatible nested formats."""
    for container, key, source in (
        (request, "reasoning_effort", "reasoning_effort"),
        (request.get("reasoning"), "effort", "reasoning.effort"),
        (
            request.get("chat_template_kwargs"),
            "reasoning_effort",
            "chat_template_kwargs",
        ),
    ):
        value = container.get(key) if isinstance(container, dict) else None
        if value is not None:
            if value not in EFFORTS:
                raise ValueError("Invalid reasoning effort")
            return value, source
    return DEFAULT_EFFORT, "default"
