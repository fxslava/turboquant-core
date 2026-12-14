from itertools import product, permutations
from functools import reduce
from operator import xor
from pathlib import Path
import re
source=Path('source/e8_codec.h').read_text()
names='first second third fourth fifth sixth seventh eighth'.split()
pairs=[(names.index(x),names.index(y)) for x,y in re.findall(r'ExchangeMicro\(sorted\.(\w+),sorted\.(\w+),',source)]*4
assert len(pairs)==28 and 'pair<4' in source
for samples in [permutations(range(8)),product([0.,-0.,1.,-1.,2.],repeat=8)]:
    for count,row in enumerate(samples,1):
        a=[(abs(v),i+8*(v<0)) for i,v in enumerate(row)]
        ref=sorted(a,key=lambda p:-p[0])
        for i,j in pairs:
            if a[j][0]>a[i][0]: a[i],a[j]=a[j],a[i]
        assert a==ref
        assert (reduce(xor,(v for _,v in a))>>3)==sum(v<0 for v in row)%2
    print(count,'passed')
