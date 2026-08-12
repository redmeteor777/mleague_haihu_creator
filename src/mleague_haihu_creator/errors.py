class HaihuCreatorError(Exception):
    """Base exception for expected, user-actionable failures."""


class ConfigurationError(HaihuCreatorError):
    pass


class ScheduleFetchError(HaihuCreatorError):
    pass


class ScheduleParseError(HaihuCreatorError):
    pass


class IdentityResolutionError(HaihuCreatorError):
    pass


class VideoProbeError(HaihuCreatorError):
    pass
