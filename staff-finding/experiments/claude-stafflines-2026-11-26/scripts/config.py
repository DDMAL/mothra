"""Per-page settings for staffline_trace.py (all coordinates in full-resolution pixels)."""
BASE = dict(
    mode='red',      # 'red' -> feature R-G (red staff lines); 'dark' -> 255-G (brown/black ink lines)
    sig=3.0,         # Gaussian sigma (px) of the vertical ridge filter ~ half line thickness
    W=200,           # strip width for peak detection
    thr=0.4,         # min mean ridge response for a strip peak
    mind=40,         # min distance between peaks in a strip
    tol=25,          # max y jump when linking strip peaks / joining chains
    maxgap=3,        # strips a chain may skip
    maxjoin=700,     # max x gap when joining chain fragments
    minchain=3,      # min strips in a chain
    lx_t=21,         # x box-smoothing of ridge map used for tracking
    tol_fine=12,     # tracking search half-window (px)
    extend=300,      # how far beyond the chain ends to look for more ink
    bgd=8,           # offset (px) of background bands above/below for contrast
    ev_tol=2,        # y tolerance when measuring contrast
    good_rel=0.5,    # columns used to estimate the line centre need strict contrast > good_rel * ref
    ev_rel=0.35,     # visible if contrast > ev_rel * (80th pct contrast of the line)
    ev_abs=4.0,
    ev_strict=True,
    local_ref=0,     # if >0: window (px) for a running contrast reference (lines that change colour)
    local_floor=0.0, # running reference never below this fraction of the whole-line reference
  # visible needs clean background on both sides of the line (not just on average)      # ... and above this absolute contrast
    robwin=301,      # running-median window (px) used to reject off-line evidence (letters, flourishes)
    maxdev=3.5,      # max departure (px) from that running median
    smooth=31,       # smoothing scale of the line centre (px)
    minrun=8,        # visible/inferred runs shorter than this are merged into neighbours
    endwin=30,       # window used to decide where a line's ink starts/ends
    minlen=300,      # min traced length to keep a line
    minvis=0.3,      # min visible fraction to keep a line
    dup=4,           # lines closer than this (median |dy|) are duplicates
    staff_gap=140,   # gap between consecutive lines that starts a new staff
    min_staff_lines=2, # groups with fewer lines are discarded (lone ruled lines, e.g. under the last text line)
    occl_band=4,     # half-height of band checked for occluding ink when extending ends
    occl_cov=0.5,    # fraction of the missing stretch that must be covered by other ink
    short_ext=0,     # always extend if the missing stretch is at most this long
    partial_frac=0.6,# lines shorter than this x the staff's median length are 'partial' (never extended)
    par_tol=0,       # if >0: px a line may depart from both neighbours before it is re-placed (inferred)
    par_win=601,     # running-median window (px) for neighbour offsets
    sib_gap=40,      # hidden stretches longer than this are re-estimated from a sibling line
    ink_dark=150,    # G-channel value below which a pixel counts as ink (occlusion test)
    ink_sat=110,     # HSV saturation above which a pixel counts as coloured ink (occlusion test)
    dp_eps=0.6,      # Douglas-Peucker tolerance (px) for output points
    maxstep=120,     # max x distance between consecutive output points
)
PAGES = {
    # Bodleian MS. Clarke 29, fol. 55v: scan shows the 55v/56r opening; target = left page.
    'BodleianClarke29_55v': dict(rois=[(1550, 3400, 600, 3350)]),
    # fol. 56r: target = right page (the left edge shows the end of 55v).
    'BodleianClarke29_56r': dict(rois=[(330, 2300, 600, 2300)]),
    # Fribourg (CH-Fco) Ms. 2, fol. 108v: single page, thin red 4-line staves, ~62 px spacing.
    'CH-Fco_Ms2_108v': dict(rois=[(1050, 4650, 800, 5300)], sig=2.0, thr=1.5, mind=25, tol=18,
                            staff_gap=100, bgd=6, tol_fine=8, smooth=41, maxdev=3.0, short_ext=4000,
                            # areas where the staff is interrupted (no staff lines drawn there):
                            boxes=[(900, 820, 1440, 1160),     # S initial, staff 1
                                   (4170, 820, 4700, 1160),    # margin cue 'aut' right of staff 1
                                   (900, 3690, 2135, 4900),    # large A initial (Angelus)
                                   (2490, 3390, 4700, 3640)],  # rubric text written over the right of staff 7
                            drop=[(5032, 6)]),                 # duplicate trace of the 2nd line of the last staff
    # Wiesbaden (D-WIl) Hs. 2, fol. 466r: two columns; staves of light-brown ink lines plus one red line.
    # Ruling is a uniform ~23 px grid; staves = 4 inked grid lines; text rows carry only faint plummet
    # baselines, which are excluded with a text-row mask.
    'D-WIl_Hs2_466r': dict(rois=[(176, 895, 180, 2700), (900, 1680, 180, 2700)], mode='dark', sig=1.2,
                           W=100, thr=2.0, mind=7, tol=5, staff_gap=45, bgd=4, tol_fine=4, ev_tol=1,
                           smooth=31, minlen=120, minchain=2, minvis=0.6,
                           keep=[(1225, 1200)],   # faint ruled staff line (vis 0.59) confirmed by eye
                           par_tol=4, par_win=5001, short_ext=800, grid_sp=23,         # ruled grid: faint ends of staff lines are extended to the staff's common ends
                           edits=[dict(y=310, x=400, infer=(0, 265)),   # line under the O initial latched onto neumes
                                  dict(y=2561, x=1400, tol=3, xmax=1470)],  # red F-line ends at x~1470
                           drop=[(1110, 3), (283, 3), (527, 3), (2380, 3)],  # spurious chains along neume heads between two staff lines extend=120, endwin=20, minrun=6,
                           maxjoin=300, dup=3, sib_gap=25, maxdev=2.0, robwin=151,
                           textmask=dict(thr=45, open=4, frac=0.12, minh=15, pad_top=4, pad_bot=6,
                                         # sparse text rows the density test misses: (y0, y1, x inside column)
                                         extra=[(1140, 1160, 500), (1400, 1421, 1200), (2205, 2230, 1200)]),
                           local_ref=301, local_floor=0.0, ev_abs=4.0),
    # Ms 608, fol. 15v: two columns of red 4-line staves (~43 px spacing); show-through from the recto.
    'Ms_608_015v': dict(rois=[(540, 1340, 400, 2960), (1460, 2350, 400, 2960)], sig=1.5, W=150, thr=2.0,
                        mind=20, tol=12, staff_gap=70, bgd=5, tol_fine=7, minlen=200, extend=150, sib_gap=30, maxdev=2.5, short_ext=600),
    # Ms 608, fol. 1v: music only in the left column (right column is text).
    'Ms-608_1v_copy': dict(rois=[(520, 1340, 400, 2960)], sig=1.5, W=150, thr=2.0, mind=20, tol=12,
                           staff_gap=70, bgd=5, tol_fine=7, minlen=200, extend=150, sib_gap=30, maxdev=2.5, short_ext=600),
}
