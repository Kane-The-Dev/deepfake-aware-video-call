__all__ = ["RealtimePreprocessor", "create_model_adapter", "get_default_profile"]


def __getattr__(name):
    if name == "RealtimePreprocessor":
        from .preprocess import RealtimePreprocessor

        return RealtimePreprocessor
    if name == "create_model_adapter":
        from .models import create_model_adapter

        return create_model_adapter
    if name == "get_default_profile":
        from .profiles import get_default_profile

        return get_default_profile
    raise AttributeError(name)
