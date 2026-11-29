"""Document ids given as text (a path, a body, a record's `question_id`): the one place
that decides what counts as an ObjectId. A malformed id is treated as an unknown one, so
callers answer it with their own not-found error rather than a 422 or a crash."""

from bson import ObjectId

from claude_exam.api.errors import ApiError


def object_id_or_none(value: object) -> ObjectId | None:
    """`value` (an ObjectId or its 24-hex string) as an ObjectId; None when it is not one."""
    return ObjectId(value) if ObjectId.is_valid(value) else None


def object_id(value: object, not_found: type[ApiError]) -> ObjectId:
    """`value` as an ObjectId; `not_found()` is raised when it is not one."""
    found = object_id_or_none(value)
    if found is None:
        raise not_found()
    return found
