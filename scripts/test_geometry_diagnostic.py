"""Count corrections separately from damage; distinguish direction and overshoot."""
from diagnose_validation_geometry import summarize

r = summarize([1, 1, 1, 1], [0, 1, 0, 0], [1, 0, 3, -1])
assert r['direction']['aligned'] == 2 and r['direction']['opposed'] == 1
assert r['direction']['base_already_exact'] == 1
assert r['direction']['aligned_but_error_increased'] == 1
assert r['absolute_error_reduced'] == 1 and r['absolute_error_increased'] == 3
for key in ['acc5', 'acc7']:
    assert r[key]['corrected'] == r[key]['new_errors'] == 1
    assert r[key]['both_wrong'] == 2 and r[key]['net_corrected'] == 0
r = summarize([0, 3], [0, 4], [0, 4])
assert r['direction']['eligible'] == 0 and r['direction']['aligned_fraction'] is None
assert r['absolute_error_unchanged'] == 2
assert r['acc5']['both_correct'] == r['acc7']['both_correct'] == 2
print('PASS: correction/damage counts, desired direction, overshoot, zero shift and clipping')
