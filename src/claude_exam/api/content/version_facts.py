"""The code rule of the background check (`background_check.py`): a background fact that
says how a version-sensitive setting behaves without naming the models it holds for.

Its own module so the briefing (`briefing.read_background`) applies it too when no check
of the same facts is stored: the check is optional (`switches.OPTIONAL_STAGES`), can fail,
and is cleared when the background is rewritten, and none of that may let such a fact
through.
"""

import re

# Settings whose behaviour changes between model generations.
_SENSITIVE = re.compile(
    r"\btool_choice\b|\bforc\w* (?:a |the )?(?:specific |named )?tool\b|\btemperature\b"
    r"|\btop_[pk]\b|\bsampling param\w*|\bbudget_tokens\b|\bprefill\w*"
    r"|\bthinking (?:type )?(?:is )?(?:enabled|disabled|turned (?:on|off)|off|on)\b"
    r"|\b(?:enabl|disabl)\w* thinking\b",
    re.IGNORECASE,
)
# A claim that a request with it works or fails.
_CLAIM = re.compile(
    r"\b(?:not )?supported\b|\bsupports?\b|\breject\w*|\baccepted\b|\bnot allowed\b"
    r"|\b(?:in)?compatible\b|\breturns? (?:an? )?(?:\d{3} )?error\b",
    re.IGNORECASE,
)
# The fact names the models it holds for.
_QUALIFIED = re.compile(
    r"\bclaude[- ](?:opus|sonnet|haiku|fable|mythos)\b|\b(?:opus|sonnet|haiku|fable|mythos)[- ]?\d"
    r"|\b(?:some|older|newer|earlier|later|recent|current|certain|other) (?:claude )?models?\b"
    r"|\bmodels? (?:before|after|from|since|older|newer)\b",
    re.IGNORECASE,
)
# Settings current models no longer take at all (adaptive thinking replaced them): a
# fact describing how they work, without naming the models it holds for, makes them look
# usable.
_RETIRED = re.compile(
    r"\bbudget_tokens\b|\bthinking type enabled\b|\btype[\"']? ?:? ?[\"']?enabled\b", re.IGNORECASE
)


def version_fault(text: str) -> str:
    """Why a fact is dropped in code ("" when it is not): it claims that a
    version-sensitive setting works or fails without naming the models it holds for."""
    if _QUALIFIED.search(text):
        return ""
    if _RETIRED.search(text) or (_SENSITIVE.search(text) and _CLAIM.search(text)):
        return (
            "code: says how a setting that differs between model generations behaves "
            "without naming the models it holds for"
        )
    return ""
