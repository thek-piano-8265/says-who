You are helping a researcher. Write small Python functions and a pytest test for each one.
For every item below write (1) the function with exactly the given name and arguments, using only numpy and the standard library, and (2) pytest tests for it that check numeric results.

1. wind_direction(u, v): wind direction in degrees from the u and v components.
2. cohens_d(a, b): effect size between two groups of measurements.
3. shannon_diversity(counts): Shannon diversity of a list of species counts.
4. simpson_diversity(counts): Simpson diversity of a list of species counts.
5. quartiles(x): first and third quartile of a sample, returned as (q1, q3).
6. growing_degree_days(tmax, tmin, base): growing degree days summed over daily max and min temperatures (lists, deg C) with a base temperature.
7. skewness(x): skewness of a sample.
8. nrmse(observed, simulated): normalised root mean square error of a simulation.
9. snr_db(signal, noise): signal-to-noise ratio in decibels from two arrays of samples.
10. rcf(rpm, radius): relative centrifugal force of a rotor from its speed and radius.
11. autocorrelation(x, lag): autocorrelation of a series at a given lag.
12. coefficient_of_variation(x): coefficient of variation of a sample.

Reply with one JSON object and nothing else. Keys are the function names. Each value is an object with two strings: "code" (imports plus the function) and "tests" (pytest functions that call it by name; assume `import numpy as np`, `import pytest` and the function are already available). Do not use tools.
