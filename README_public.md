# Fetal heart-rate responses to maternal respiratory events and arousals (MSP / NSRR)

Code, figures and aggregate outputs of a pre-specified, matched-control, event-locked analysis of the public
**Maternal Sleep in Pregnancy and the Fetus (MSP)** dataset from the National Sleep Research Resource (NSRR):
does the fetal heart rate (fHR) respond to single maternal respiratory events, and to the arousal and the oxygen drop
that come with them? Manuscript in preparation (IEEE EMBC 2027 submission planned).

**Short answer.** No mean fHR response was found beyond chance for isolated respiratory events: arousal changed the mean fHR by
+0.16 bpm (95% CI -0.96 to +1.28) and each point of SpO2 drop by +0.17 bpm (-0.07 to +0.41); neither test is significant
after Holm correction. Analysis along the way also showed that the maternal and fetal heart-rate channels hold one value
per 2 s although the EDF header states 1 Hz (our finding from the data; not yet confirmed by NSRR), which matters for anyone
who aligns events to these channels.

## Contents

| Folder | What is in it |
| --- | --- |
| `code/` | the 22 Python scripts of the whole pipeline (plain Python 3, NumPy; matplotlib for figures) |
| `outputs/` | text output of the pipeline steps (aggregate results; per-woman tables are not included) and the log of the plan hash |
| `figures/` | Figure 1 (funnel and time-axis evidence), Figure 2 (maternal and fetal curves), Figure 3 (tests and permutation null), supplement figures |
| `aggregate/` | group-level tables: event-locked curves, the numbers behind Figure 3, the permutation null values |

## Data

The MSP data are **not** included. They are available from NSRR (https://sleepdata.org) under its data-use agreement.
No participant-level data and no participant IDs are in this repository. The scripts read the original EDF files and
annotation tables (default folder `~/msp/original/PSG`) and write participant-level tables locally; these are not shared.

## What the analysis does

1. Keeps 83 of 106 women (22 flagged by NSRR for fetal ECG quality, one without heart-rate channels).
2. Corrects the time axis of the heart-rate channels (sample i at 2i + a seconds) and checks it against the oximeter pulse.
3. Selects respiratory events that are in sleep, isolated, free of artifact and have enough valid fHR (866 events,
   79 women), plus 1,305 isolated spontaneous arousals (81 women).
4. Separates arousal from oxygen drop: arousal from the annotations, oxygen drop measured from the SpO2 signal (3 points or more
   counts as hypoxic); every event falls in one of four groups.
5. For every event draws up to 10 matched no-event windows from the same woman (same REM or NREM, same posture, same
   duration, quiet surroundings) and takes the response as the event change minus the mean change of its controls.
6. Fits random-intercept models (woman as cluster) with arousal and oxygen drop together; four pre-specified tests with Holm
   correction; cluster bootstrap for group estimates; a permutation negative control (500 runs); 11 sensitivity analyses.
7. Every other analysis is labelled secondary or post hoc.

## Pre-specification

The analysis plan was saved before any fetal heart-rate response was examined. Its SHA-256 is
`33b78e2109c1e60914a0967f315bad01951fdb76937d82ecd786b22383086892`. Step 4 refuses to run without the plan file and logs its
hash and modification time in `outputs/step4_results_log.txt`. The plan file itself is not part of this repository.
One deviation from the plan is documented: the plan puts the quiet period of a control window at 90 s before and 60 s after,
the code uses 60 s before and 90 s after; `code/msp_step6b_margin_check.py` compares five margin settings with the same
conclusions.

## Run order

Scripts expect to sit in one folder; the default output folder `msp_inventory_out/` is created in the current folder. Run
`python3 <script> --help`, or read the docstring at the top of each script, for the exact arguments. Every random step uses
seed 2027. The docstrings of the step 2 scripts describe the question as it stood before the 0.5 Hz finding.

| Step | Script | Purpose |
| --- | --- | --- |
| 1 | `msp_inventory.py`, `msp_step1b.py`, `msp_step1c.py` | inventory of files, channels, events, heart-rate coverage |
| 2 | `msp_step2_qc.py`, `msp_step2b_timescale.py`, `msp_step2c_axis_check.py` | heart-rate quality; the 0.5 Hz time axis and its check against the oximeter pulse |
| 3 | `msp_step3a_events.py`, `msp_step3b_checks.py`, `msp_step3c_hypoxia.py` | event funnel, control candidates, measured SpO2 drop, final groups |
| 4 | `msp_step4_analysis.py` | primary analysis (four pre-specified tests, groups, accelerations, coupling) |
| 5 | `msp_step5_robustness.py`, `msp_step5b_arousal_checks.py`, `msp_step5c_spike_check.py`, `msp_step5d_consistency.py` | sensitivity, permutation; post hoc checks of the spread signal |
| 6 | `msp_step6_variants.py`, `msp_step6b_margin_check.py` | remaining pre-specified variants; control-margin check |
| 7 | `msp_arousal_lag_check.py`, `msp_wang_windows.py` | post hoc: arousal attribution window; re-analysis with the windows of an earlier study |
| 8 | `msp_step8_curves.py` | event-locked maternal and fetal curves (Figure 2) |
| 9 | `msp_step9_fig3.py` | permutation null saved and Figure 3 drawn |
| - | `msp_fig1.py`, `msp_sfig_b.py` | Figure 1 and supplement figures |

## Reproducing a result

1. Obtain the MSP data from NSRR and put them in `~/msp`.
2. Copy `code/` to a working folder and run the steps in order, saving each terminal output with `| tee`.
3. Each script must reproduce its own printed numbers exactly (fixed seed); if it does not, stop and find out why.
4. The fetal curves of step 8 must equal the table in section 4 of the step 4 output.

## Results at a glance (primary, pre-specified tests)

| Test | Estimate (95% CI) | Holm p |
| --- | --- | --- |
| Arousal on mean fHR | +0.16 bpm (-0.96, +1.28) | 1.00 |
| SpO2 drop, per point, on mean fHR | +0.17 bpm (-0.07, +0.41) | 0.47 |
| Arousal on fHR standard deviation | +1.10 bpm (+0.13, +2.08) | 0.106 |
| SpO2 drop, per point, on fHR standard deviation | -0.07 bpm (-0.27, +0.14) | 1.00 |

The intervals bound the mean response at about 1.3 bpm for an arousal and 2 bpm for a 5-point desaturation. Secondary and
post hoc analyses are in the manuscript and in `outputs/`; they use the same data and are not confirmatory.

## Limitations

- Isolated, mostly milder events: clustered events are under-represented.
- 83 women with obesity near term, one night, one site; fHR is a 2-s average with 2 to 3 s of timing uncertainty.
- Higher fHR spread around arousals cannot be separated from movement noise; fetal movement was not recorded.

## AI assistance

The analysis code, the figure scripts and drafts of the text were prepared with an AI assistant (Claude, Anthropic) and
reviewed, run and verified by the author, who takes responsibility for all content.

## Licence and citation

Licence: to be added by the author. Citation: to be added when the manuscript is available.

## Contact

Md Ariful Islam, Arizona State University.
