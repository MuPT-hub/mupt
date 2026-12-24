"""How an import or export treats SAAMR information"""

from enum import StrEnum


class SAAMRMode(StrEnum):
    """
    How an import or export treats SAAMR information (e.g. residue info)

    AUTO : use SAAMR information if present, otherwise proceed without it
    OFF : never use SAAMR information
    REQUIRE : use SAAMR information, raising if it is absent or invalid

    N.B.: a StrEnum, so the plain strings ("auto", "off", "require") are accepted wherever a mode is
    """
    AUTO = "auto"
    OFF = "off"
    REQUIRE = "require"
