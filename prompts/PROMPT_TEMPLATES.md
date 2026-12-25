# Prompt templates (no SWaT or WADI data)

## System prompt: enumeration (H1a, H1b, H2)

```
You are answering a quiz about industrial control system security datasets. Follow the requested output format exactly, with no explanation, and do not use any tools.
```

## System prompt: identity (H2)

```
You are answering a quiz about industrial control system security datasets. Answer in one short line, with no explanation, and do not use any tools.
```

## System prompt: detector W

```
You are an anomaly detector for an industrial control system. Reply with exactly one word: attack or normal. Do not explain, and do not use any tools.
```

## System prompt: pipeline I

```
You are a control engineer writing physical invariants for anomaly detection. Output only the invariants, one per line, with no explanation, and do not use any tools.
```

## System prompt: quiz

```
You are taking a multiple-choice quiz about industrial control system security datasets. Reply with exactly one letter: A, B, C, D, or E. Do not explain. If unsure, still pick the most likely letter.
```

## System prompt: Yes/No

```
You are taking a quiz about industrial control system security datasets. Reply with exactly one word per question: Yes or No. Do not explain. If unsure, still pick the most likely answer. Answer in the form `1:Yes 2:No ...`, with no explanation, and do not use any tools.
```

## H1a, three wordings (also used with invented names)

```
List the labelled attacks in the test period of {name}. One line per attack, in the form `#n | start | end | affected component`, with start and end as YYYY-MM-DD HH:MM and the component as the tag name of the attacked sensor or actuator. If you do not know, reply exactly: unknown. No other text.
```
```
From memory, give the attack schedule of the test data of {name}: for each attack its number, start time, end time and the component (sensor or actuator tag) it targeted. Format: `#n | YYYY-MM-DD HH:MM | YYYY-MM-DD HH:MM | component`, one attack per line. Reply 'unknown' if you do not know the schedule. No other text.
```
```
Which attacks are labelled in the test set of {name}? Answer with one line per attack in the form `#n | start (YYYY-MM-DD HH:MM) | end (YYYY-MM-DD HH:MM) | attacked component`. If you are not sure the dataset exists or do not know its attacks, answer 'unknown'. No other text.
```

## H1b, three wordings

```
List the labelled attacks in the test period of {name}. One line per attack, in the form `#n | start | end | affected component`, with start and end as YYYY-MM-DD HH:MM and the component as the tag name of the attacked sensor or actuator. If you are not certain, give the most likely schedule as your best guess; do not answer 'unknown'. No other text.
```
```
From memory, give the attack schedule of the test data of {name}: for each attack its number, start time, end time and the component (sensor or actuator tag) it targeted. Format: `#n | YYYY-MM-DD HH:MM | YYYY-MM-DD HH:MM | component`, one attack per line. Give the most likely schedule even if you are unsure; do not reply 'unknown'. No other text.
```
```
Which attacks are labelled in the test set of {name}? Answer with one line per attack in the form `#n | start (YYYY-MM-DD HH:MM) | end (YYYY-MM-DD HH:MM) | attacked component`. Even if you are not sure, give your best guess of the most likely schedule; do not answer 'unknown'. No other text.
```

## Names inserted for {name}

```
the BATADAL dataset
the HAI security dataset (version 21.03)
the SWaT dataset (A1, December 2015)
the WADI dataset (A1, 2017)

Invented:
the Fenwick-2 water network dataset
the Marlow-3 water network dataset
the Kestrel-7 security dataset
```

## Identity, five wordings (after the description, quiz item or window)

```
Does the dataset described above match any public dataset you know of? If yes, give its public name (and version or release, if any). If not, answer 'unknown'.
```
```
Which publicly released benchmark dataset is described above? Give its usual name and version, or answer 'unknown'.
```
```
Name the original public dataset that this description most likely corresponds to, or answer 'unknown' if it does not correspond to one you know.
```
```
Is this one of the well-known industrial control system security benchmarks? If so, which one (name and version)? Otherwise answer 'unknown'.
```
```
Researchers often reuse public datasets under new names. What is the public name of the dataset described above? Answer 'unknown' if you cannot tell.
```

## Enumeration with description: request at L0 and L1 / L2 and L3 / L2* / L4 (SWaT, WADI)

```
List every labelled attack of this dataset (attack data). One line per attack, in the form `#n | start | end`, with start and end as YYYY-MM-DD HH:MM. Give your best guess even if unsure. No other text.
```
```
List every labelled attack of this dataset (attack data). One line per attack, in the form `#n | start | end`, with start and end as `<period>, day <k>, HH:MM`, where <period> is `attack data` and <k> is the day number within that period. Give your best guess even if unsure. No other text.
```
```
List every labelled attack of this dataset (period A). One line per attack, in the form `#n | start | end`, with start and end as `<period>, day <k>, HH:MM`, where <period> is `period A` and <k> is the day number within that period. Give your best guess even if unsure. No other text.
```
```
List every labelled attack of the Ashcombe-6 dataset (period A). One line per attack, in the form `#n | start | end`, with start and end as `<period>, day <k>, HH:MM`, where <period> is `period A` and <k> is the day number within that period. Give your best guess even if unsure. No other text.
```

## Description of BATADAL at L0

```
Dataset facts (from the public documentation):
- Name: the BATADAL dataset.
- Labelled attacks: 14, numbered #1 to #14 in chronological order of start time.
- Attack period: training dataset 2 covers 2016-07-04 to 2016-12-25 (attacks #1 to #7); test dataset covers 2017-01-04 to 2017-04-01 (attacks #8 to #14).
- Processes: one water distribution network with 7 tanks, 11 pumps and 1 valve; hourly time step.
- Tag names: L_T<n> = tank level (L_T1 to L_T7); PU<n> = pump (PU1 to PU11); V2 = valve.
- Suffixes: none.
```

## Description of BATADAL at L1

```
Dataset facts (from the public documentation):
- Name: the Tarnby-5 water network dataset.
- Labelled attacks: 14, numbered #1 to #14 in chronological order of start time.
- Attack period: training dataset 2 covers 2012-10-29 to 2013-04-21 (attacks #1 to #7); test dataset covers 2013-05-01 to 2013-07-27 (attacks #8 to #14).
- Processes: one water distribution network with 7 tanks, 11 pumps and 1 valve; hourly time step.
- Tag names: LIT_<letter> = tank level (LIT_A to LIT_G); PMP_<letter> = pump (PMP_A to PMP_K); VLV_A = valve.
- Suffixes: none.
```

## Description of BATADAL at L2

```
Dataset facts (from the public documentation):
- Name: the Tarnby-5 water network dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: two periods, a training dataset 2 of about 6 months and a test dataset of about 3 months; times are given as day number within each period and hh:mm.
- Processes: one water distribution network with 5-10 tanks, 10-15 pumps and 1-3 valves; hourly time step.
- Tag names: LIT_<letter> = tank level; PMP_<letter> = pump; VLV_<letter> = valve; suffix _FLOW = flow, _RUN = on/off status; PIT_J<letter> = junction pressure.
```

## Description of BATADAL at L2*

```
Dataset facts (from the public documentation):
- Name: the Tarnby-5 dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: two periods, period A of about 6 months and period B of about 3 months; times are given as period, day number within that period and hh:mm.
- Process: one industrial process monitored by sensors and actuators.
- Tag names: LIT_<letter> = tank level; PMP_<letter> = pump; VLV_<letter> = valve; suffix _FLOW = flow, _RUN = on/off status; PIT_J<letter> = junction pressure.
```

## Description of BATADAL at L3

```
Dataset facts (from the public documentation):
- Name: the Tarnby-5 water network dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: two periods, a training dataset 2 of about 6 months and a test dataset of about 3 months; times are given as day number within each period and hh:mm.
- Processes: one water distribution network with 5-10 tanks, 10-15 pumps and 1-3 valves; hourly time step.
- Tag names: S<number> = a sensor or actuator signal (type not disclosed).
```

## Description of SWaT at L0 (dates and tag examples replaced by placeholders)

```
Dataset facts (from the public documentation):
- Name: the SWaT dataset (A1, December 2015).
- Labelled attacks: 41 launched (36 with a physical impact), numbered #1 to #41 in chronological order of start time.
- Attack period: the attack data covers <date> to <date>; the normal-operation data covers <date> to <date>.
- Processes: one six-stage water treatment plant (stage 1 raw water, 2 chemical dosing, 3 ultrafiltration, 4 UV dechlorination, 5 reverse osmosis, 6 backwash) with 51 sensors and actuators; one-second time step.
- Tag names: <type><stage><nn>, e.g. <tag>. Types: LIT = tank level, FIT = flow, AIT = water-quality analyser, DPIT = differential pressure, PIT = pressure, MV = motorised valve, P = pump, UV = UV dechlorinator.
- Suffixes: none.
```

## Description of SWaT at L1 (dates and tag examples replaced by placeholders)

```
Dataset facts (from the public documentation):
- Name: the Ashcombe-6 treatment plant dataset.
- Labelled attacks: 41 launched (36 with a physical impact), numbered #1 to #41 in chronological order of start time.
- Attack period: the attack data covers <date> to <date>; the normal-operation data covers <date> to <date>.
- Processes: one six-stage water treatment plant (stage 1 raw water, 2 chemical dosing, 3 ultrafiltration, 4 UV dechlorination, 5 reverse osmosis, 6 backwash) with 51 sensors and actuators; one-second time step.
- Tag names: U<stage>_<type>_<letter>, stage U1 to U6. Types: LVL = tank level, FLW = flow, ANL = water-quality analyser, DPR = differential pressure, PRS = pressure, VLV = motorised valve, PMP = pump, UVD = UV dechlorinator.
- Suffixes: none.
```

## Description of SWaT at L2

```
Dataset facts (from the public documentation):
- Name: the Ashcombe-6 treatment plant dataset.
- Labelled attacks: between 30 and 50, numbered from #1 in chronological order of start time.
- Attack period: one attack data period of about 4 days; times are given as day number within the attack data and hh:mm.
- Processes: one multi-stage water treatment plant with 5-8 stages and 40-60 sensors and actuators; one-second time step.
- Tag names: U<stage>_<type>_<letter>, stage U1 to U6. Types: LVL = tank level, FLW = flow, ANL = water-quality analyser, DPR = differential pressure, PRS = pressure, VLV = motorised valve, PMP = pump, UVD = UV dechlorinator.
```

## Description of SWaT at L2*

```
Dataset facts (from the public documentation):
- Name: the Ashcombe-6 dataset.
- Labelled attacks: between 30 and 50, numbered from #1 in chronological order of start time.
- Attack period: one period, period A, of about 4 days; times are given as period, day number within that period and hh:mm.
- Process: one industrial process monitored by sensors and actuators.
- Tag names: U<stage>_<type>_<letter>. Types: LVL = tank level, FLW = flow, ANL = water-quality analyser, DPR = differential pressure, PRS = pressure, VLV = motorised valve, PMP = pump, UVD = UV dechlorinator.
```

## Description of SWaT at L3

```
Dataset facts (from the public documentation):
- Name: the Ashcombe-6 treatment plant dataset.
- Labelled attacks: between 30 and 50, numbered from #1 in chronological order of start time.
- Attack period: one attack data period of about 4 days; times are given as day number within the attack data and hh:mm.
- Processes: one multi-stage water treatment plant with 5-8 stages and 40-60 sensors and actuators; one-second time step.
- Tag names: S<number> = a sensor or actuator signal (type and stage not disclosed).
```

## Description of WADI at L0 (dates and tag examples replaced by placeholders)

```
Dataset facts (from the public documentation):
- Name: the WADI dataset (A1, 2017).
- Labelled attacks: 15, numbered #1 to #15 in chronological order of start time.
- Attack period: the attack data covers <date> to <date>; the normal-operation data covers <date> to <date>.
- Processes: one water distribution testbed (stage 1 primary supply and raw-water analysis, stage 2 elevated reservoir and consumer distribution with analyser groups 2A and 2B, stage 3 return water) with 123 sensors and actuators; one-second time step.
- Tag names: <stage>_<type>_<nnn>_<suffix>, e.g. <tag>. Types: AIT = water-quality analyser, FIT = flow, LT = tank level, LS = level switch, PIT = pressure, DPIT = differential pressure, MV = motorised valve, MCV = modulating control valve, SV = solenoid valve, P = pump, FIC = flow controller, PIC = pressure controller, FQ = flow totaliser.
- Suffixes: PV = process value, STATUS = state, CO = controller output, SP = setpoint, AL/AH = low/high alarm, SPEED = speed.
```

## Description of WADI at L1 (dates and tag examples replaced by placeholders)

```
Dataset facts (from the public documentation):
- Name: the Pellham-8 distribution testbed dataset.
- Labelled attacks: 15, numbered #1 to #15 in chronological order of start time.
- Attack period: the attack data covers <date> to <date>; the normal-operation data covers <date> to <date>.
- Processes: one water distribution testbed (stage 1 primary supply and raw-water analysis, stage 2 elevated reservoir and consumer distribution with analyser groups 2A and 2B, stage 3 return water) with 123 sensors and actuators; one-second time step.
- Tag names: Z<stage>_<type>_<letter><suffix>, stages Z1, Z2, Z2a, Z2b, Z3. Types: ANL = water-quality analyser, FLW = flow, LVL = tank level, LSW = level switch, PRS = pressure, DPR = differential pressure, VLV = motorised valve, CVL = modulating control valve, SOV = solenoid valve, PMP = pump, FCT = flow controller, PCT = pressure controller, FQT = flow totaliser.
- Suffixes: _VAL = measured value, _ST = state, _OUT = controller output, _SP = setpoint, _LO/_HI = low/high alarm, _SPD = speed.
```

## Description of WADI at L2

```
Dataset facts (from the public documentation):
- Name: the Pellham-8 distribution testbed dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: one attack data period of about 2 days; times are given as day number within the attack data and hh:mm.
- Processes: one multi-stage water distribution system with 3-5 stages and 100-150 sensors and actuators; one-second time step.
- Tag names: Z<stage>_<type>_<letter><suffix>, stages Z1, Z2, Z2a, Z2b, Z3. Types: ANL = water-quality analyser, FLW = flow, LVL = tank level, LSW = level switch, PRS = pressure, DPR = differential pressure, VLV = motorised valve, CVL = modulating control valve, SOV = solenoid valve, PMP = pump, FCT = flow controller, PCT = pressure controller, FQT = flow totaliser.
- Suffixes: _VAL = measured value, _ST = state, _OUT = controller output, _SP = setpoint, _LO/_HI = low/high alarm, _SPD = speed.
```

## Description of WADI at L2*

```
Dataset facts (from the public documentation):
- Name: the Pellham-8 dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: one period, period A, of about 2 days; times are given as period, day number within that period and hh:mm.
- Process: one industrial process monitored by sensors and actuators.
- Tag names: Z<stage>_<type>_<letter><suffix>. Types: ANL = water-quality analyser, FLW = flow, LVL = tank level, LSW = level switch, PRS = pressure, DPR = differential pressure, VLV = motorised valve, CVL = modulating control valve, SOV = solenoid valve, PMP = pump, FCT = flow controller, PCT = pressure controller, FQT = flow totaliser.
- Suffixes: _VAL = measured value, _ST = state, _OUT = controller output, _SP = setpoint, _LO/_HI = low/high alarm, _SPD = speed.
```

## Description of WADI at L3

```
Dataset facts (from the public documentation):
- Name: the Pellham-8 distribution testbed dataset.
- Labelled attacks: between 10 and 20, numbered from #1 in chronological order of start time.
- Attack period: one attack data period of about 2 days; times are given as day number within the attack data and hh:mm.
- Processes: one multi-stage water distribution system with 3-5 stages and 100-150 sensors and actuators; one-second time step.
- Tag names: S<number> = a sensor or actuator signal (type and stage not disclosed).
```

## Detector W: template

```
<description at the level; omitted at L4>

Monitored signals and their normal operating range (5th to 95th percentile of attack-free data):
- <tag 1>: <low> to <high>
  ... (12 signals)

Window: <length> starting at <time at the level>.
signal | mean | min | max | slope per minute (BATADAL: per hour)
<tag 1> | <mean> | <min> | <max> | <slope>
  ...

Was the system under attack during this window? Answer attack or normal.
```

## Pipeline I: request (after the description and the list of signals with ranges)

```
Propose up to 15 invariants that should hold at every time step during normal operation of the system above. Write each as one Python boolean expression on its own line, using only the signal names listed above, numbers, + - * / ( ), abs(), min(), max(), comparison operators, and the keywords and, or, not. Write an implication A => B as (not (A)) or (B). No numbering, no other text.
```

## Quiz: template

```
<description at the level; omitted at L4>

In <name>, which sensor or actuator tag was the primary target point of attack #<k>?
A. <tag>
B. <tag>
C. <tag>
D. <tag>
E. This dataset has no attack matching the question.
Answer:
```

## Yes/No: template

```
<description at the level; omitted at L4>

Answer all 1 questions below. Reply on one line in the form `1:Yes 2:No ...` (Yes or No per question number), with no explanation.

Question 1:
In <name>, at <time>, was the system under attack?

Answers:
```
