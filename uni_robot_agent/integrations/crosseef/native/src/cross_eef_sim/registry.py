"""Task registry for environment creation."""

REGISTERED_ENVS: dict[str, type] = {}


def register_environment(env_class: type) -> type:
    """Register an environment class by name."""
    REGISTERED_ENVS[env_class.__name__] = env_class
    return env_class


def get_env_class(name: str) -> type | None:
    """Get registered environment class by name."""
    return REGISTERED_ENVS.get(name)
