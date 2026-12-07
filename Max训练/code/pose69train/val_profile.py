"""Identity of the optional fixed epoch-validation subset."""

QUICK_PROFILE = 'quick-val-64-v1'
QUICK_LIMIT = 64


def quick_validation(config):
    return config.get('epoch_validation_profile') == QUICK_PROFILE and config.get('validation_samples') == QUICK_LIMIT


def validation_profile(config):
    if quick_validation(config):
        return QUICK_PROFILE
    return 'full-val' if config.get('validation_samples',1024) is None else 'limited-val'
