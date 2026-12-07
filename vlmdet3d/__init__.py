__all__ = [
    "get_default_parser",
    "initialize_trainer",
    "launch_from_slurm",
    "launch_from_torch",
]


def __getattr__(name: str):
    if name == "initialize_trainer":
        from .initialize.initialize_trainer import initialize_trainer

        return initialize_trainer
    if name in {"get_default_parser", "launch_from_slurm", "launch_from_torch"}:
        from .initialize import launch

        return getattr(launch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
