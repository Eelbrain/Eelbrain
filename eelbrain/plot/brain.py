# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
# autoflake: skip_file
"""Plot source space NDVars on brain surfaces with :class:`mne.viz.Brain` (PyVista)."""

from ._brain import (
    SequencePlotter,
    brain,
    cluster, dspm, p_map, annot, annot_legend,
    butterfly,
    bin_table, dspm_bin_table,
    copy,
)
