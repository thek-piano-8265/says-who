# Says Who?

One short note for every expected number in a test suite: where did it come from?

A test that passes tells you the code agrees with an expected number. It tells you something about the science only if that number came from somewhere other than the code. This folder holds a small working prototype and the pilot data behind it.

## Try it

Python 3.9 or later, no other packages needed.

```bash
python says_who.py draft path/to/tests    # writes SAYS_WHO.csv beside the tests; never overwrites a note
python says_who.py check path/to/tests    # how many numbers rest on a source outside the code?
python says_who.py check path/to/tests --strict   # exit 1 while any number is unsaid
```

Test files are read as text. They are never changed and never run.

Kinds of source: `published`, `by_hand`, `other_software`, `certified`, `test_file`, `own_output`. `own_output` is an honest answer: fine for spotting change, silent about truth.

`example/` holds two skewness tests from the pilot. Both pass. One expects 0.71 for the values 0, 0, 3 and the other expects 1.73. The notes show why: they use two different definitions.

## Pilot data

| Folder | What it holds |
|---|---|
| `scan/ledger.csv` | 23,872 expected numbers from the test suites of 24 published Python packages |
| `scan/audit_sample.csv` | 60 randomly drawn tests (seed 4379), what the scanner said and what a reading of the test said |
| `echo/` | One request for twelve small functions with tests, the answers of four separate coding-model sessions, and the results of swapping their tests |

Rebuild the figures:

```bash
python scan/says_who_scan.py path/to/source-archive.tar.gz --out scan/parts/name.csv   # once per package
cd scan && python summarise.py && cd ..
python audit_labels.py
python echo/cross_run.py          # needs numpy and pytest
python -m pytest tests example    # needs numpy and pytest
```

### What the pilot found

* 24 packages, 23,872 expected numbers with four or more significant digits, 3,015 tests.
* Weighted from the 60 tests read: 14% (95% range 7 to 21%) name an outside source, 15% check a value in a file the test reads, 5% say the number is the code's own output, 8% hold a constant, an input or a table total, and 58% (45 to 70%) state a computed result with no origin.
* In four sessions, all 48 function-and-test pairs passed. With the tests swapped between sessions, 16 of 144 pairings failed, all in `skewness` and `rcf`.

### Limits

* Packages were picked by hand. Those with fewer than 20 such numbers were left out of the summary.
* The scanner looks for hints with a word list. Of 20 tests it marked as sourced, 12 were; of 40 it marked as unsourced, 2 did name a source. The percentages above come from the reading, not from the scanner.
* The sample has been labelled once. A missing note does not mean a wrong number.
* Python only. Tests of a property, such as symmetry, hold no expected number.

## Licence

Code: MIT (see `LICENSE`). Data files (`*.csv`, `*.json`): CC BY 4.0. Numbers in `scan/ledger.csv` are quoted from the test suites of the packages named there, which keep their own licences.
