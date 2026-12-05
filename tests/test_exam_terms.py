from claude_exam.api.pipeline.decompose import invented_numbers
from claude_exam.api.pipeline.exam_terms import lost_numbers


def test_a_number_the_source_lacks_is_invented():
    assert invented_numbers("Reviews pass most of the time.", ["Only 73 reviews pass."]) == ["73"]


def test_a_number_word_of_the_source_may_be_written_as_digits():
    source = "Its performance findings are wrong about half the time."
    assert invented_numbers(source, ["Findings are about 50% wrong."]) == []
    assert invented_numbers("Run it twice, on two branches.", ["2 runs on 2 branches"]) == []
    assert invented_numbers("a quarter of the tickets", ["25% of tickets"]) == []


def test_a_number_word_only_covers_its_own_number():
    assert invented_numbers("wrong about half the time", ["wrong 60% of the time"]) == ["60"]


def test_number_words_are_whole_words():
    # "someone" holds "one", "often" holds "ten": neither states a number.
    assert invented_numbers("someone often retries", ["1 retry, 10 times"]) == ["1", "10"]


def test_a_number_word_keeps_a_digit_of_the_original():
    assert lost_numbers("Three agents and 2 tools.", "three agents and two tools") == []
    assert lost_numbers("Three agents and 2 tools.", "three agents and some tools") == ["2"]
