# Truth tables for SWaT and WADI

The attack lists are not included. Build them from the files supplied by the data owner; the result is `swat.csv` and `wadi.csv` in `$ICS_DATA/truth/`.

**SWaT.** Run `python load_swat_truth.py swat <attack list, xlsx>`. The loader drops the 5 entries that have no end time (no physical impact), leaving 36. Five entries carry the previous year; add one year to every attack that lies outside the time span of the attack file, and check that each attack then coincides with the labels in the file.

**WADI.** The spreadsheet and the document disagree or are incomplete in 9 of 15 rows. Type the list into a CSV file with the columns `Attack #, Start Time, End Time, Attack Point` under these rules, then run `python load_swat_truth.py wadi <file>`:

1. Where the spreadsheet gives a date outside the time span of the attack file, take the date from the document.
2. Where a time is misprinted in the spreadsheet, take it from the document.
3. Where the spreadsheet repeats an attack number, use the number implied by the order (the document merges these two attacks into one row; keep them separate).
4. The row without a number belongs to the attack before it; use the interval given in the document.
5. Where the document dates an attack inside another attack, use the date in the spreadsheet.
6. Write attack points as column names of the data file; separate several points by `;`.

All 15 attacks must lie inside the time span of the attack file.

**BATADAL and HAI 21.03** are public. The scripts expect `batadal.csv` and `hai_21.03.csv` in the same folder with the columns `attack_no, start, end, duration_s, duration_h, primary_point, all_points` (HAI: also `start_full`).
