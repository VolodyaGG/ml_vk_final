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
def family(hist):
    n=len(hist)
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    pred=[]
    for exponent in powers:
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
        pred.append((np.sqrt(np.mean(future,axis=0))+events[n:n+H]@w)**2+wave/3)
    return np.array(pred)
def selection(hist):
    n=len(hist)
    starts=[n-p for p in periods]
    if min(starts)<480:
        return 2,None
    risks=np.array([daily(hist[m:m+H],family(hist[:m])).mean(axis=1) for m in starts])
    winner=risks.mean(axis=0).argmin()
    return (winner if (risks[:,winner]<risks[:,2]).all() else 2),risks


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



# m10
def models(hist):
    n=len(hist)
    power=powers[selection(hist)[0]]
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    X=np.stack([np.array([np.ones(len(x)),(x/n)**power]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T for p in periods for a in (252,261)])
    def fit(start=0,penalty=0):
        A=X[:,start:n]
        B=A.swapaxes(1,2)
        reg=np.diag([0.,0.,penalty,penalty,0.,0.]+[0.5]*6)*(n-start)
        return np.linalg.solve(B@A+reg,B@u[start:,None])
    def finish(coeff):
        curves=(X@coeff)[:,:,0]
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/3
    base=fit()
    out={'M7':finish(base)}
    for scale in (.01,.05,.20):
        out[f'ridge{scale}']=finish(fit(penalty=scale))
    for fraction in (.5,.75):
        cuts=np.linspace(0,max(0,min(n-675,int(n*(1-fraction)))),5,dtype=int)
        out[f'window{fraction}']=np.mean([finish(fit(s)) for s in cuts],axis=0)
    A=X[:,:n]
    B=A.swapaxes(1,2)
    reg=np.diag([0.]*6+[.5]*6)*n
    for group,indices in [('trend',[1]),('wave',[2,3]),('both',[1,2,3])]:
        # Уравнения для общей оценки коэффициентов с учётом различий остальных параметров
        for strength in (.1,1.):
            R=np.diag(np.isin(np.arange(12),indices)*strength*n)
            inv=np.linalg.inv(B@A+reg+R)
            b=inv@(B@u[:,None])
            center=np.linalg.solve(np.eye(12)-inv.mean(axis=0)@R,b.mean(axis=0))
            out[f'{group}{strength}']=finish(b+inv@R@center)
    for period in (63,121,261,625):
        phase=np.arange(n)%period
        counts=np.bincount(phase)[phase]
        for exponent in (-1,1):
            weights=counts.astype(float)**exponent
            W=B*(weights/weights.mean())
            out[f'phase{period}_{exponent}']=finish(np.linalg.solve(W@A+reg,W@u[:,None]))
    for blocks in (5,10):
        forecasts=[]
        for ids in np.array_split(np.arange(n),blocks):
            wt=np.ones(n)
            wt[ids]=0
            W=B*(wt/wt.mean())
            forecasts.append(finish(np.linalg.solve(W@A+reg,W@u[:,None])))
        out[f'median{blocks}']=np.median(forecasts,axis=0)
        out[f'jack{blocks}']=2*out['M7']-np.mean(forecasts,axis=0)
    for span in (21,63,121):
        for side in ('end','start','both'):
            wt=np.ones(n)
            ramp=np.sin(np.linspace(0,np.pi/2,span))**2
            if side!='end': wt[:span]=ramp
            if side!='start': wt[-span:]=ramp[::-1]
            W=B*(wt/wt.mean())
            out[f'{side}{span}']=finish(np.linalg.solve(W@A+reg,W@u[:,None]))
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M7,axis=0).sum(),'change':{k:np.mean(v-p['M7']) for k,v in p.items()}}).sort_values('late').round(7).to_string())


# r10
def models(hist):
    n=len(hist)
    power=powers[selection(hist)[0]]
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    X=np.stack([np.array([np.ones(len(x)),(x/n)**power]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T for p in periods for a in (252,261)])
    def fit(start=0,penalty=0):
        A=X[:,start:n]
        B=A.swapaxes(1,2)
        reg=np.diag([0.,0.,penalty,penalty,0.,0.]+[0.5]*6)*(n-start)
        return np.linalg.solve(B@A+reg,B@u[start:,None])
    def finish(coeff):
        curves=(X@coeff)[:,:,0]
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/3
    base=fit()
    out={'M7':finish(base)}
    residual=z-np.exp((X@base)[:,:n,0]).mean(axis=0)
    def waves(periods):
        D=np.column_stack([f(2*np.pi*x/p) for p in periods for f in (np.sin,np.cos)])
        return D[n:]@np.linalg.lstsq(D[:n],residual,rcond=None)[0]
    core=out['M7']-waves((150,73,54))/3
    for name,group in [('basic',[150,73,54]),('quarter',[150,73,54,91.25]),('month',[150,73,54,22.8]),('fast',[150,73,54,41]),('half',[150,73,54,182.5]),('double',[150,73,54,300]),('beat',[150,73,54,48,58]),('pair',[150,73,54,41,91.25])]:
        wave=waves(group)
        for weight in (1/3,0.5,0.75):
            out[name+str(round(weight,2))]=core+weight*wave
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M7,axis=0).sum(),'change':{k:np.mean(v-p['M7']) for k,v in p.items()}}).sort_values('late').round(7).to_string())


# c10
def models(hist):
    n=len(hist)
    power=powers[selection(hist)[0]]
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    X=np.stack([np.array([np.ones(len(x)),(x/n)**power]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T for p in periods for a in (252,261)])
    def fit(start=0,penalty=0):
        A=X[:,start:n]
        B=A.swapaxes(1,2)
        reg=np.diag([0.,0.,penalty,penalty,0.,0.]+[0.5]*6)*(n-start)
        return np.linalg.solve(B@A+reg,B@u[start:,None])
    def finish(coeff):
        curves=(X@coeff)[:,:,0]
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/3
    base=fit()
    out={'M7':finish(base)}
    residual=z-np.exp((X@base)[:,:n,0]).mean(axis=0)
    def waves(periods):
        D=np.column_stack([f(2*np.pi*x/p) for p in periods for f in (np.sin,np.cos)])
        return D[n:]@np.linalg.lstsq(D[:n],residual,rcond=None)[0]
    core=out['M7']-waves((150,73,54))/3
    A=X[:,:n]
    reg=np.diag([0.]*6+[.5]*6)*n
    for span in (0,63,121):
        wt=np.ones(n)
        if span:
            wt[-span:]=np.sin(np.linspace(np.pi/2,0,span))**2
        W=A.swapaxes(1,2)*(wt/wt.mean())
        coeff=np.linalg.solve(W@A+reg,W@u[:,None])
        residual=z-np.exp((X@coeff)[:,:n,0]).mean(axis=0)
        core=finish(coeff)-waves((150,73,54))/3
        for name,group in [('fast',[150,73,54,41]),('pair',[150,73,54,41,91.25])]:
            wave=waves(group)
            for weight in (1/3,0.5):
                out[f'{span}_{name}_{weight:.2f}']=core+weight*wave
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M7,axis=0).sum(),'change':{k:np.mean(v-p['M7']) for k,v in p.items()}}).sort_values('late').round(7).to_string())


# st10
def models(hist):
    n=len(hist)
    power=powers[selection(hist)[0]]
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    X=np.stack([np.array([np.ones(len(x)),(x/n)**power]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T for p in periods for a in (252,261)])
    def fit(start=0,penalty=0):
        A=X[:,start:n]
        B=A.swapaxes(1,2)
        reg=np.diag([0.,0.,penalty,penalty,0.,0.]+[0.5]*6)*(n-start)
        return np.linalg.solve(B@A+reg,B@u[start:,None])
    def finish(coeff):
        curves=(X@coeff)[:,:,0]
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/3
    base=fit()
    out={'M7':finish(base)}
    residual=z-np.exp((X@base)[:,:n,0]).mean(axis=0)
    def waves(periods):
        D=np.column_stack([f(2*np.pi*x/p) for p in periods for f in (np.sin,np.cos)])
        return D[n:]@np.linalg.lstsq(D[:n],residual,rcond=None)[0]
    core=out['M7']-waves((150,73,54))/3
    for name,group in [('fast',[150,73,54,41]),('pair',[150,73,54,41,91.25]),('base',[150,73,54])]:
        D=np.column_stack([f(2*np.pi*x/p) for p in group for f in (np.sin,np.cos)])
        def fit_wave(ids):
            return np.linalg.lstsq(D[ids],residual[ids],rcond=None)[0].reshape(-1,2)
        a=fit_wave(np.arange(n))
        for span in [121,242,363]:
            tail=fit_wave(np.arange(n-span,n))
            old=fit_wave(np.arange(n-span))
            cos=(old*tail).sum(axis=1)/np.maximum(1e-9,np.linalg.norm(old,axis=1)*np.linalg.norm(tail,axis=1))
            for key,weight in [('soft',(1+cos)/4),('hard',np.maximum(0,cos)*.5),('blend',(1+cos)/3)]:
                out[f'{name}_{span}_{key}']=core+D[n:]@(weight[:,None]*a).ravel()
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M7,axis=0).sum(),'change':{k:np.mean(v-p['M7']) for k,v in p.items()}}).sort_values('late').round(7).to_string())


# ar10
def models(hist):
    n=len(hist)
    power=powers[selection(hist)[0]]
    w=shared(np.sqrt(hist))
    z=(np.sqrt(hist)-events[:n]@w)**2
    x=np.arange(n+H)
    u=np.log(z)
    Z=np.column_stack([f(2*np.pi*x/p) for p in (150,73,54) for f in (np.sin,np.cos)])
    X=np.stack([np.array([np.ones(len(x)),(x/n)**power]+[f(2*np.pi*x/P) for P in (p,a,50,52,54) for f in (np.sin,np.cos)]).T for p in periods for a in (252,261)])
    def fit(start=0,penalty=0):
        A=X[:,start:n]
        B=A.swapaxes(1,2)
        reg=np.diag([0.,0.,penalty,penalty,0.,0.]+[0.5]*6)*(n-start)
        return np.linalg.solve(B@A+reg,B@u[start:,None])
    def finish(coeff):
        curves=(X@coeff)[:,:,0]
        residual=z-np.exp(curves[:,:n]).mean(axis=0)
        wave=Z[n:]@np.linalg.lstsq(Z[:n],residual,rcond=None)[0]
        offset=np.median(u[-30:]-curves[:,n-30:n],axis=1)
        future=np.exp(curves[:,n:]+offset[:,None]*np.exp(-np.arange(1,H+1)/15))
        return (np.sqrt(future.mean(axis=0))+events[n:n+H]@w)**2+wave/3
    base=fit()
    out={'M7':finish(base)}
    residual=z-np.exp((X@base)[:,:n,0]).mean(axis=0)
    def waves(periods):
        D=np.column_stack([f(2*np.pi*x/p) for p in periods for f in (np.sin,np.cos)])
        return D[n:]@np.linalg.lstsq(D[:n],residual,rcond=None)[0]
    core=out['M7']-waves((150,73,54))/3
    curves=(X@base)[:,:,0]
    unshifted=(np.sqrt(np.mean(np.exp(curves[:,n:]),axis=0))+events[n:n+H]@w)**2
    for name,group in [('fast',[150,73,54,41]),('pair',[150,73,54,41,91.25]),('base',[150,73,54])]:
        D=np.column_stack([f(2*np.pi*x/p) for p in group for f in (np.sin,np.cos)])
        wave=D@np.linalg.lstsq(D[:n],residual,rcond=None)[0]/3
        r=residual-wave[:n]
        for order in [3,10,21,42]:
            L=np.lib.stride_tricks.sliding_window_view(r,order+1)
            F=L[:,:order]
            c=np.linalg.solve(F.T@F+np.eye(order)*n*np.var(r)*.1,F.T@L[:,-1])
            seq=np.r_[r,np.zeros(H)]
            for i in range(n,n+H):
                seq[i]=seq[i-order:i]@c
            out[f'{name}_{order}']=unshifted+wave[n:]+seq[n:]
    return out

e=summary(evaluate([604,725,846,967]))
t=summary(evaluate([1088,1209,1330]))
q=pd.DataFrame({n:{k:daily(y[n:n+H],p).mean() for k,p in models(y[:n]).items()} for n in range(638,1089,30)}).T
p=models(y)
print(pd.DataFrame({'early':e['mean'],'late':t['mean'],'far':t.far,'last':t['last'],'full':q.mean(),'wins':q.lt(q.M7,axis=0).sum(),'change':{k:np.mean(v-p['M7']) for k,v in p.items()}}).sort_values('late').round(7).to_string())
