"""
Registry for models, processors, and other components.
Simplified from LAVIS registry.
"""


class Registry:
    """
    Registry for model and processor classes.
    """

    mapping = {
        "model_name_mapping": {},
        "processor_name_mapping": {},
        "state": {},
        "paths": {},
    }

    @classmethod
    def register_model(cls, name):
        """
        Register a model class.
        """

        def wrap(model_cls):
            cls.mapping["model_name_mapping"][name] = model_cls
            return model_cls

        return wrap

    @classmethod
    def register_processor(cls, name):
        """
        Register a processor class.
        """

        def wrap(processor_cls):
            cls.mapping["processor_name_mapping"][name] = processor_cls
            return processor_cls

        return wrap

    @classmethod
    def get_model_class(cls, name):
        return cls.mapping["model_name_mapping"].get(name, None)

    @classmethod
    def get_processor_class(cls, name):
        return cls.mapping["processor_name_mapping"].get(name, None)

    @classmethod
    def list_models(cls):
        return sorted(cls.mapping["model_name_mapping"].keys())

    @classmethod
    def list_processors(cls):
        return sorted(cls.mapping["processor_name_mapping"].keys())

    @classmethod
    def get_path(cls, name):
        return cls.mapping["paths"].get(name, None)

    @classmethod
    def register_path(cls, name, path):
        cls.mapping["paths"][name] = path

    @classmethod
    def get(cls, name, default=None, no_warning=False):
        """
        Get a value from the state dict.
        """
        return cls.mapping["state"].get(name, default)

    @classmethod
    def register(cls, name, obj):
        """
        Register an object to the state dict.
        """
        cls.mapping["state"][name] = obj


registry = Registry()
