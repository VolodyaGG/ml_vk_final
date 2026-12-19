from pathlib import Path
import numpy as np
import pandas as pd

data = Path('../../materials')
train = pd.read_csv(data / 'Train.csv', parse_dates=['<DATE>'])
sample = pd.read_csv(data / 'sample_submission.csv')
y = train['<CLOSE>'].to_numpy(float)
H = len(sample)
assert len(y) == 1451 and H == 363
assert np.array_equal(train.id, np.arange(len(y)))
assert np.array_equal(sample.id, len(y) + np.arange(H))
assert pd.DatetimeIndex(train['<DATE>']).equals(pd.bdate_range('2020-01-01', '2025-07-23'))
assert np.isfinite(y).all() and (y > 0).all()
print('История и горизонт', len(y), H)

import sys
print(sys.version, np.__version__, pd.__version__)
def daily(actual, pred):
    return 2 * np.abs(actual - pred) / (np.abs(actual) + np.abs(pred))
holidays = [(1, 1), (2, 23), (3, 8), (5, 9), (9, 1)]
lags = np.arange(-4, 5)
dates = pd.bdate_range('2020-01-01', '2026-12-14')
assert dates[:len(y)].equals(pd.DatetimeIndex(train['<DATE>']))
assert len(dates) == len(y) + H

def calendar():
    # Индикаторы типа события и смещения в будних днях.
    X = np.zeros((len(dates), len(holidays), len(lags)))
    for j, (month, day) in enumerate(holidays):
        for year in range(dates[0].year, dates[-1].year + 1):
            center = dates.searchsorted(pd.Timestamp(year, month, day))
            rows = center + lags
            valid = (rows >= 0) & (rows < len(dates))
            X[rows[valid], j, valid] = 1
    return X.reshape(len(dates), -1)

events = calendar()

def profiles(history, strength=1.0, smooth=1.0):
    X = events[:len(history)]
    background = pd.Series(history).where(X.sum(axis=1) == 0)
    background = background.rolling(45, center=True, min_periods=5).mean()
    assert background.notna().all()
    residual = history - background.to_numpy()
    # Нулевые значения за границами окна, штраф за вторые разности.
    I = np.eye(len(lags))
    D = np.diff(np.pad(I, ((1, 1), (0, 0))), n=2, axis=0)
    penalty = np.kron(np.eye(len(holidays)), strength*I + smooth*(D.T @ D))
    return np.linalg.solve(X.T @ X + penalty, X.T @ residual)

def shared(history, strength=0.25, smooth=0.5):
    M = profiles(history, strength, smooth).reshape(len(holidays), -1)
    # Первая сингулярная компонента задаёт общую форму пяти пиков.
    _, _, V = np.linalg.svd(M, full_matrices=False)
    shape = V[0]
    return np.outer(M @ shape, shape).ravel()
powers=np.array([1.,1.05,1.10,1.15,1.20])
periods=(600,625,650,675)

def refined(hist, group, weight, exponents):
    n=len(hist)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in group for f in (np.sin,np.cos)])
    pred=[]
    for exponent in exponents:
        fits=[]
        future=[]
        for p in periods:
            for a in (252,261):
                X=np.array([np.ones(len(x)),(x/n)**exponent]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T
                A=X[:n]
                reg=np.diag([0.]*6+[n/2]*6)
                coeff=np.linalg.solve(A.T@A+reg,A.T@u)
                fits.append(np.exp(A@coeff))
                future.append(np.exp(X[n:]@coeff+np.median((u-A@coeff)[-30:])*np.exp(-np.arange(1,H+1)/15)))
        residual=z-np.mean(fits,axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        pred.append((np.sqrt(np.mean(future,axis=0))+events[n:n+H]@w)**2+weight*wave)
    return np.array(pred)
grid=np.round(np.arange(1,1.201,.01),2)

def choose(hist):
    starts=[len(hist)-p for p in periods]
    if min(starts)<480:
        return 1.10,None
    errors=np.array([daily(hist[m:m+H],refined(hist[:m],(150,73,54,41),.5,grid)).mean(axis=1) for m in starts])
    idx=errors.mean(axis=0).argmin()
    return (grid[idx] if np.all(errors[:,idx]<errors[:,10]) else 1.10),errors


def evaluate(starts):
    rows = []
    cache = {}
    for b in starts:
        for g in (0,121,242):
            n = b-g
            if n < 604:
                continue
            if n not in cache:
                cache[n] = models(y[:n])
            actual = y[b:b+121]
            for label, pred in cache[n].items():
                p = pred[g:g+121]
                avg = lambda z: np.array([z[i:i+21].mean() for i in range(0,len(z),21)])
                rows.append([label,b,g,daily(actual,p).mean(),(p/actual-1).mean(),
                             daily(avg(actual),avg(p)).mean()])
    return pd.DataFrame(rows,columns=['model','block','gap','smape','bias','level21'])

def summary(t):
    m = t.groupby(['model','block']).smape.mean().unstack()
    return pd.DataFrame({'mean':m.mean(axis=1),'far':t[t.gap==242].groupby('model').smape.mean(),
                         'last':m.iloc[:,-1],'worst':m.max(axis=1),
                         'level21':t.groupby(['model','block']).level21.mean().groupby('model').mean()})




print("Сравнение 1")
def models(hist):
    n=len(hist)
    power=choose(hist)[0]
    x=np.arange(n+H)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    u=np.log(z)
    def harmonic(group):
        return np.column_stack([f(2*np.pi*x/P) for P in group for f in (np.sin,np.cos)])
    def predict(short,extra,penalty,mode):
        L=harmonic(extra)
        curves=[]
        for p in periods:
            for a in (252,261):
                X=np.column_stack([np.ones(len(x)),(x/n)**power,harmonic((p,a,*short))])
                r=[0.]*6+[.5]*2*len(short)
                if mode=='joint':
                    X=np.column_stack([X,L])
                    r+=[penalty]*L.shape[1]
                A=X[:n]
                beta=np.linalg.solve(A.T@A+n*np.diag(r),A.T@u)
                curves.append(X@beta)
        curves=np.array(curves)
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        core=(np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2
        if mode=='joint':
            return core
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=L[n:]@np.linalg.lstsq(L[:n],residual,rcond=None)[0]
        return core+penalty*wave
    out={}
    for name,short in [('all',(50,52,54)),('single',(50,52)),('none',())]:
        for weight in (.25,.5,1.):
            out[f'{name}_joint_{weight}']=predict(short,(150,73,54,41),weight,'joint')
        for weight in (.33,.5,.67):
            out[f'{name}_separate_{weight}']=predict(short,(150,73,54,41),weight,'separate')
    out['M10']=out.pop('all_separate_0.5')
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M10,axis=0).sum(),'change':{k:np.mean(abs(v-p['M10'])) for k,v in p.items()}}).sort_values('late').round(7).to_string())

print("Сравнение 2")
def models(hist):
    n=len(hist)
    power=choose(hist)[0]
    x=np.arange(n+H)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    u=np.log(z)
    def harmonic(group):
        return np.column_stack([f(2*np.pi*x/P) for P in group for f in (np.sin,np.cos)])
    def predict(short,extra,penalty,mode):
        L=harmonic(extra)
        curves=[]
        for p in periods:
            for a in (252,261):
                X=np.column_stack([np.ones(len(x)),(x/n)**power,harmonic((p,a,*short))])
                r=[0.]*6+[.5]*2*len(short)
                if mode=='joint':
                    X=np.column_stack([X,L])
                    r+=[penalty]*L.shape[1]
                A=X[:n]
                beta=np.linalg.solve(A.T@A+n*np.diag(r),A.T@u)
                curves.append(X@beta)
        curves=np.array(curves)
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        core=(np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2
        if mode=='joint':
            return core
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=L[n:]@np.linalg.lstsq(L[:n],residual,rcond=None)[0]
        return core+penalty*wave
    out={}
    periods0=np.array([150.,73.,54.,41.])
    def forecast(g):
        return predict((50,52,54),g,.5,'separate')
    base=forecast(periods0)
    out['M10']=base
    for j in range(4):
        for delta in (.25,.5,1.):
            group=periods0.copy()
            group[j]=1/(1/group[j]+delta/n)
            left=forecast(group)
            group[j]=1/(1/periods0[j]-delta/n)
            right=forecast(group)
            out[f'{j}_avg_{delta}']=(2*base+left+right)/4
            out[f'{j}_left_{delta}']=left
            out[f'{j}_right_{delta}']=right
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M10,axis=0).sum(),'change':{k:np.mean(abs(v-p['M10'])) for k,v in p.items()}}).sort_values('late').round(7).to_string())

print("Сравнение 3")
def models(hist):
    n=len(hist)
    power=choose(hist)[0]
    x=np.arange(n+H)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    u=np.log(z)
    def harmonic(group):
        return np.column_stack([f(2*np.pi*x/P) for P in group for f in (np.sin,np.cos)])
    X=np.stack([np.column_stack([np.ones(len(x)),(x/n)**power,harmonic((p,a,50,52,54))]) for p in periods for a in (252,261)])
    A=X[:,:n]
    reg=np.diag([0.]*6+[.5]*6)*n
    L=harmonic((150,73,54,41))
    def fit(wt):
        W=A.swapaxes(1,2)*(wt/wt.mean())
        coeff=np.linalg.solve(W@A+reg,W@u[:,None])
        return (X@coeff)[:,:,0]
    def finish(curves):
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=L[n:]@np.linalg.lstsq(L[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/2
    base=fit(np.ones(n))
    out={'M10':finish(base)}
    residual=z-np.exp(base[:,:n]).mean(axis=0)
    for width in (21,63,121,252):
        for name,signal in [('ret',np.r_[0,np.diff(z)]),('res',residual),('raw',z),('log',u)]:
            s=pd.Series(signal).rolling(width,center=True,min_periods=5).std().to_numpy()
            for alpha in (-1,1):
                out[f'{name}_{width}_{alpha}']=finish(fit((s/np.median(s))**alpha))
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M10,axis=0).sum(),'change':{k:np.mean(abs(v-p['M10'])) for k,v in p.items()}}).sort_values('late').round(7).to_string())

print("Сравнение 4")
def models(hist):
    n=len(hist)
    power=choose(hist)[0]
    x=np.arange(n+H)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    u=np.log(z)
    def harmonic(group):
        return np.column_stack([f(2*np.pi*x/P) for P in group for f in (np.sin,np.cos)])
    X=np.stack([np.column_stack([np.ones(len(x)),(x/n)**power,harmonic((p,a,50,52,54))]) for p in periods for a in (252,261)])
    A=X[:,:n]
    reg=np.diag([0.]*6+[.5]*6)*n
    L=harmonic((150,73,54,41))
    def fit(wt):
        W=A.swapaxes(1,2)*(wt/wt.mean())
        coeff=np.linalg.solve(W@A+reg,W@u[:,None])
        return (X@coeff)[:,:,0]
    def finish(curves):
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=L[n:]@np.linalg.lstsq(L[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/2
    base=fit(np.ones(n))
    out={'M10':finish(base)}
    residual=z-np.exp(base[:,:n]).mean(axis=0)
    for width in (21,63,121,252):
        s=pd.Series(u).rolling(width,center=True,min_periods=5).std()
        for delta in (-.5,-.25,0,.25,.5):
            wt=s.shift(int(width*delta)).bfill().ffill().to_numpy()
            for alpha in (1,2):
                out[f'{width}_{delta}_{alpha}']=finish(fit(wt**alpha))
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M10,axis=0).sum(),'change':{k:np.mean(abs(v-p['M10'])) for k,v in p.items()}}).sort_values('late').round(7).to_string())

print("Сравнение 5")
def models(hist):
    n=len(hist)
    power=choose(hist)[0]
    x=np.arange(n+H)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    u=np.log(z)
    def harmonic(group):
        return np.column_stack([f(2*np.pi*x/P) for P in group for f in (np.sin,np.cos)])
    X=np.stack([np.column_stack([np.ones(len(x)),(x/n)**power,harmonic((p,a,50,52,54))]) for p in periods for a in (252,261)])
    A=X[:,:n]
    reg=np.diag([0.]*6+[.5]*6)*n
    L=harmonic((150,73,54,41))
    def fit(wt):
        W=A.swapaxes(1,2)*(wt/wt.mean())
        coeff=np.linalg.solve(W@A+reg,W@u[:,None])
        return (X@coeff)[:,:,0]
    def finish(curves):
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=L[n:]@np.linalg.lstsq(L[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/2
    base=fit(np.ones(n))
    out={'M10':finish(base)}
    residual=z-np.exp(base[:,:n]).mean(axis=0)
    for width in (63,121):
        s=pd.Series(u).rolling(width,center=True,min_periods=5).std().to_numpy()
        for alpha in (1,2):
            c=fit(s**alpha)
            for cycle in (54,41):
                g=[150,73,54,41]
                j=g.index(cycle)
                preds=[]
                for shift in (-1,0,1):
                    g[j]=1/(1/cycle+shift/n)
                    L=harmonic(g)
                    preds.append(finish(c))
                out[f'{width}_{alpha}_{cycle}_avg']=np.average(preds,axis=0,weights=[1,2,1])
                out[f'{width}_{alpha}_{cycle}_low']=preds[0]
                out[f'{width}_{alpha}_{cycle}_high']=preds[2]
                out[f'{width}_{alpha}_core']=preds[1]
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M10,axis=0).sum(),'change':{k:np.mean(abs(v-p['M10'])) for k,v in p.items()}}).sort_values('late').round(7).to_string())
