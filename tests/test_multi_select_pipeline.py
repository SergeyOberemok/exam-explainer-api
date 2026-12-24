"""Multi-select questions ("Select TWO") in the soft leak check, which looks at every
correct answer."""

from claude_exam.api.pipeline.leaks import points_at_correct
from test_contract import MULTI


def test_the_soft_check_looks_at_every_correct_answer():
    found = points_at_correct(["Store every secret in the store, never in logs"], MULTI, [0, 2])
    assert "a correct answer C" in found
    assert points_at_correct(["Nothing related at all"], MULTI, [0, 2]) == ""
