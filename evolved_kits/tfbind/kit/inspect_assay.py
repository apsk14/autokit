"""Development-only exploration using the system Python standard library."""
import os, zipfile, ast, struct, array, random, math

def load():
    out = {}
    with zipfile.ZipFile(os.environ['ASSAY_TRAIN']) as z:
        for name in ['class_x', 'class_y']:
            raw = z.read(name + '.npy')
            version = raw[6]
            hsize = 2 if version == 1 else 4
            size = int.from_bytes(raw[8:8+hsize], 'little')
            header = ast.literal_eval(raw[8+hsize:8+hsize+size].decode())
            data = raw[8+hsize+size:]
            out[name] = (header, data)
    hx, x = out['class_x']; hy, y = out['class_y']
    y = array.array('d', y)
    x = [tuple(x[i:i+8]) for i in range(0,len(x),8)]
    return x,list(y)

def corr(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    ab=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    return ab/math.sqrt(sum((x-ma)**2 for x in a)*sum((x-mb)**2 for x in b))

def ranks(a):
    order=sorted(range(len(a)),key=a.__getitem__); r=[0.]*len(a)
    start=0
    while start<len(a):
        end=start+1
        while end<len(a) and a[order[end]]==a[order[start]]: end+=1
        for i in order[start:end]:r[i]=(start+end-1)/2
        start=end
    return r

def rc(s):return tuple(3-t for t in s[::-1])

if __name__=='__main__':
    x,y=load(); print('n',len(y),'first',x[:2],y[:2]); sy=sorted(y)
    print('quantiles',[sy[min(len(y)-1,int(q*len(y)))] for q in [0,.01,.1,.25,.5,.75,.9,.99,1]])
    lookup=dict(zip(x,y)); a=[]; b=[]
    for s,v in zip(x,y):
        if rc(s) in lookup:a.append(v); b.append(lookup[rc(s)])
    print('RC pairs',len(a),'pearson',corr(a,b),'spearman',corr(ranks(a),ranks(b)))
    ry=ranks(y)
    for pos in range(8):
        print('position',pos,[(sum(ry[i] for i,s in enumerate(x) if s[pos]==base)/sum(s[pos]==base for s in x)/len(y)) for base in range(4)])
    print('duplicates',len(x)-len(set(x)))
