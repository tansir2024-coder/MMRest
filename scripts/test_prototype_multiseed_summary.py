"""Known factorial effects, seed pairing and sample standard deviation."""
from compare_prototype_multiseed import contrasts, stats

seeds = [1111, 2222, 3333]
table = {v: {} for v in ('RawS', 'RawD', 'L2S', 'L2D')}
for i, seed in enumerate(seeds):
    base = 10. + i * 10
    for v, offset in [('RawD', 0.), ('RawS', 2.), ('L2D', -1.), ('L2S', 4.)]:
        table[v][seed] = {'mae': base + offset}
result = contrasts(table, seeds)
assert result['gradient_in_raw_space']['values'] == [2., 2., 2.]
assert result['gradient_in_l2_space']['values'] == [5., 5., 5.]
assert result['normalization_without_gradient']['improved_seeds'] == 3
assert result['normalization_with_gradient']['values'] == [2., 2., 2.]
assert result['interaction']['values'] == [3., 3., 3.]
assert stats([1., 2., 3.])['std_sample_ddof1'] == 1.
assert contrasts(table, seeds[1:])['interaction']['values'] == [3., 3.]
print('PASS: paired contrasts, interaction sign, new-seed subset and ddof=1')
