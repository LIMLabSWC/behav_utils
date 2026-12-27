"""The named colours: roles only; the names that one project had there until 1.2 still work, with a warning."""

import matplotlib.colors as mcolors
import pytest

from behav_utils.plotting import COLOURS, PALETTE, get_colour

ROLES = {'correct', 'error', 'no_response', 'mean_line', 'sem_fill', 'default'}


def test_colours_lists_the_roles_only():
    assert set(COLOURS) == ROLES
    assert all(mcolors.is_color_like(c) for c in COLOURS.values())


@pytest.mark.parametrize('look_up', [lambda name: COLOURS[name], COLOURS.get, get_colour])
def test_an_old_name_still_gives_its_colour_with_a_warning(look_up):
    with pytest.warns(DeprecationWarning, match="write '#4682B4'"):
        assert look_up('BE') == '#4682B4'


def test_the_warning_points_at_the_line_that_uses_the_name():
    with pytest.warns(DeprecationWarning) as caught:
        COLOURS['SC']
        COLOURS.get('SC')
    assert [w.filename for w in caught] == [__file__, __file__]


@pytest.mark.filterwarnings('error')
def test_roles_colours_and_unknown_names_are_looked_up_without_a_warning():
    assert get_colour('correct') == COLOURS['correct'] == COLOURS.get('correct')
    assert get_colour(len(PALETTE)) == PALETTE[0]
    assert get_colour('#ff0000') == '#ff0000' and get_colour((0.1, 0.2, 0.3)) == (0.1, 0.2, 0.3)
    assert COLOURS.get('no such role') is None and COLOURS.get('no such role', 'red') == 'red'
    with pytest.raises(KeyError, match='no such role'):
        COLOURS['no such role']


@pytest.mark.filterwarnings('error')
def test_a_project_can_set_a_name_of_its_own():
    COLOURS['BE'] = 'red'
    try:
        assert COLOURS['BE'] == COLOURS.get('BE') == get_colour('BE') == 'red'
    finally:
        del COLOURS['BE']
