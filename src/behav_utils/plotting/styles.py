"""
Shared Plotting Styles

Colours, palettes, themes, and defaults for all behav_utils plots.

Usage:
    from behav_utils.plotting.styles import PALETTE, UM_CMAP, apply_style
    apply_style()

    # Use indexed colours for consistent group comparisons
    for i, (label, group) in enumerate(groups.items()):
        plot_psychometric_curve(curve, ax=ax, color=PALETTE[i], label=label)
"""

import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

# =============================================================================
# COLOUR PALETTES
# =============================================================================

# ── Main palette (indexed for sequential use) ────────────────────────
# Use PALETTE[0], PALETTE[1], ... for consistent colouring across plots.
PALETTE = [
    '#1f77b4',   # 0  blue
    '#ff7f0e',   # 1  orange
    '#2ca02c',   # 2  green
    '#d62728',   # 3  red
    '#9467bd',   # 4  purple
    '#8c564b',   # 5  brown
    '#e377c2',   # 6  pink
    '#7f7f7f',   # 7  grey
    '#bcbd22',   # 8  olive
    '#17becf',   # 9  teal
]

# ── Named colours (semantic use) ─────────────────────────────────────
# One project's names, in COLOURS until 1.2: they give their colour with a DeprecationWarning, and go in 2.0.
_OLD_COLOURS = {
    'BE': '#4682B4', 'SC': '#FF8C00',
    'naive': '#E74C3C', 'expert': '#2ECC71', 'post_shift': '#F39C12', 're_adapted': '#3498DB',
    'inference': '#3498DB', 'updating': '#E74C3C', 'unknown': '#95A5A6',
    'distribution_shift': '#4682B4', 'rule_flip': '#FF8C00', 'range_change': '#2ECC71',
}


class _Colours(dict):
    """The colour of each role; ``_OLD_COLOURS`` are still found, but neither listed nor counted."""

    def _old(self, name):
        colour = _OLD_COLOURS[name]
        warnings.warn(f"COLOURS[{name!r}] is one project's colour and leaves behav_utils in 2.0: write {colour!r}, "
                      'or keep your own dict of colours', DeprecationWarning, stacklevel=3)
        return colour

    def __missing__(self, name):
        if name in _OLD_COLOURS:
            return self._old(name)
        raise KeyError(name)

    def get(self, name, default=None):
        if name not in self and name in _OLD_COLOURS:
            return self._old(name)
        return super().get(name, default)


COLOURS = _Colours({
    # Trial outcomes
    'correct':     '#2ECC71',
    'error':       '#E74C3C',
    'no_response': '#95A5A6',

    # Plotting defaults
    'mean_line':  '#2C3E50',
    'sem_fill':   '#2C3E50',
    'default':    '#4682B4',
})

# =============================================================================
# COLOURMAPS
# =============================================================================

UM_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'update_matrix',
    [(253/255, 120/255, 6/255), (1, 1, 1), (120/255, 0/255, 220/255)],
)

SESSION_CMAP = plt.cm.viridis
BIN_CMAP = plt.cm.coolwarm


# =============================================================================
# STYLE DEFAULTS
# =============================================================================

DEFAULT_DPI = 100
DEFAULT_FONT_SIZE = 10
DEFAULT_FIGURE_WIDTH = 10.0
DEFAULT_LINE_WIDTH = 1.5
DEFAULT_MARKER_SIZE = 5
DEFAULT_ALPHA = 0.7
SEM_ALPHA = 0.15


def apply_style(dpi: int = DEFAULT_DPI, font_size: float = DEFAULT_FONT_SIZE) -> None:
    """
    Apply default behav_utils style to matplotlib.

    It sets matplotlib's ``rcParams`` for the rest of the session: white backgrounds, no top or right spines,
    and tight bounding boxes when saving.

    Args:
        dpi: Figure resolution, in dots per inch.
        font_size: Base font size, in points.
    """
    plt.rcParams.update({
        'figure.dpi': dpi,
        'font.size': font_size,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
    })


# =============================================================================
# COLOUR HELPERS
# =============================================================================

def get_colour(index_or_name):
    """
    A colour from an index into ``PALETTE`` (wrapping round), a role in ``COLOURS``, or a colour itself.

    ``get_colour(0)`` is ``PALETTE[0]``, ``get_colour('correct')`` is ``COLOURS['correct']``, and a colour such as
    ``'#ff0000'`` comes back unchanged.

    Args:
        index_or_name: The index, role or colour.

    Returns:
        The colour.
    """
    if isinstance(index_or_name, int):
        return PALETTE[index_or_name % len(PALETTE)]
    return COLOURS.get(index_or_name, index_or_name)  # a colour itself comes back unchanged
