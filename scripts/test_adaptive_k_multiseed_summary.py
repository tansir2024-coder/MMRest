"""Oracles for paired signs and separation of reused/new-seed results."""
from summarize_adaptive_k_multiseed import stats, contrasts

assert stats([1.,3.])['mean']==2.
assert abs(stats([1.,3.])['std_sample_ddof1']-2**.5)<1e-12
assert stats([2.])['std_sample_ddof1'] is None
table={name:{} for name in ('Fixed7S','Fixed6S','GateS')}
for i,s in enumerate((1111,4444,5555)):
    for name,values in [('Fixed7S',[1.,1.,1.]),('Fixed6S',[.9,1.1,.8]),('GateS',[.5,1.2,.7])]:
        table[name][s]={'best':{'mae':values[i]}}
all_results=contrasts(table,[1111,4444,5555])
new_results=contrasts(table,[4444,5555])
new=new_results['GateS_minus_Fixed6S']
assert abs(new['mean'])<1e-12 and new['improved_seeds']==1 and new['total_seeds']==2
assert all_results['GateS_minus_Fixed6S']['mean'] < -.1
assert new['values'][0]>0 and new['values'][1]<0
print('PASS: sample standard deviation, paired signs, seed order and separate new-seed evidence')
