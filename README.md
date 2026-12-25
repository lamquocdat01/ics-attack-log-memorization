# ics-attack-log-memorization

Code and aggregate results of a study that measures whether large language models already know the published attack schedules of industrial control system (ICS) data sets, whether anonymisation hides the data set from them, and what this does to detection scores.

## Contents
| Folder | Content |
|---|---|
| `code/` | Anonymisation ladder, item construction, call runner, scoring, recounts, tables and figures |
| `prompts/` | Prompt templates; dates and tag examples of SWaT and WADI are placeholders |
| `results/` | Aggregate scores (JSON: all reported numbers; CSV: one row per set, model and level) |
| `hashes/` | SHA-256 of the raw call logs and of the internal protocol |

## What runs from the repository
```
pip install -r requirements.txt
cd code
python p4_tables.py
```
This is the only script that runs from the repository alone. It writes the tables (LaTeX), the figures (PDF) and the number macros to `output/`, from `results/`. The table of exploratory values from the phases before the freeze (S11) is not rebuilt; its values are in `results/numbers_exploratory.json`.

Every other script needs an input that is not included. If the input is missing, the script stops with a message that names it.

| Script | Needs data requested from iTrust | Needs raw logs or item files (not released) | Calls a model |
|---|---|---|---|
| `load_swat_truth.py` | yes | no | no |
| `p2b_build.py`, `p2b_test.py`, `p2b_ladder.py`, `p3_prompts.py` | yes | yes (`p2b_ladder.py`: no) | no |
| `p2b_run.py`, `p2b_ollama.py` | yes | call list from `p2b_build.py` | yes |
| `p2b_score.py`, `p2b_recount.py`, `p3_recount.py`, `p4_analyze.py`, `p4_recount.py` | yes | yes | no |
| `p2_analyze.py`, `p2a_score_wrap.py`, `p2_recount.py`, `p2_test.py`, `test_anon_ladder.py`, `p1_analyze.py`, `p1b_analyze.py` | no | yes | no |
| `s0c_run.py`, `s0d_run.py`, `p1_run.py`, `p1b_run.py`, `p2_run.py`, `p2_ollama.py` | no | yes | yes |

`anon_ladder.py`, `config.py` and `restricted_facts.py` are modules, not scripts.

## What is not included, and why
Raw model responses and filled prompts for SWaT and WADI are not released: the responses reproduce the attack lists and the prompts contain values derived from the recordings. The code contains no tag name or time stamp of an attack from these sets. SWaT and WADI must be requested from iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design. BATADAL and HAI are public.

## Setup for the full pipeline
1. Set `ICS_DATA`, `ICS_RESTRICTED`, `CLAUDE_EXE` and `ICS_EMPTY_CWD` (see `code/config.py`).
2. Fill in `code/facts.example.json` and save it as `$ICS_RESTRICTED/facts.json`.
3. Build the truth tables (`code/BUILD_TRUTH_TABLES.md`).

## Order of the main scripts
| Step | Script |
|---|---|
| Ladder and tests | `anon_ladder.py`, `p2b_ladder.py`, `test_anon_ladder.py`, `p2b_test.py` |
| Call lists | `p2_run.py build` (seen sets), `p2b_build.py` (SWaT, WADI) |
| Calls | `p2_run.py`, `p2b_run.py`; open models: `p2_ollama.py`, `p2b_ollama.py` |
| Scoring | `p2a_score_wrap.py`, `p2b_score.py` |
| Independent recounts | `p2_recount.py`, `p2b_recount.py`, `p3_recount.py`, `p4_recount.py` |
| Post hoc analyses | `p4_analyze.py` |
| Tables and figures | `p4_tables.py` |

The scripts prefixed `s0`, `p1` and `p1b` come from the exploratory phases; later scripts import functions from them. New calls will not reproduce the original responses exactly, because sampling settings cannot be fixed; the scoring of existing logs is deterministic.

## The code is a cleaned copy
Local paths were moved to `config.py`, facts from restricted files to `restricted_facts.py`, and notes were translated. The hashes in the protocol therefore refer to the original files, not to these copies. Scoring rules are unchanged.

## Licence
MIT, for the code. The data sets keep their own terms.
