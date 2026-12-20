import pandas as pd

def metrics(frame, pred):
    y = frame.target
    p = int((pred != 'NONE').sum())
    t = int((y != 'NONE').sum())
    c = int(((pred == y) & (y != 'NONE')).sum())
    return dict(P=p, T=t, C=c, precision=c/p if p else 0, recall=c/t if t else 0,
                f1=2*c/(p+t) if p+t else 0,
                extra=int(((pred != 'NONE') & (y == 'NONE')).sum()),
                missed=int(((pred == 'NONE') & (y != 'NONE')).sum()),
                wrong=int(((pred != 'NONE') & (y != 'NONE') & (pred != y)).sum()))

def evaluate(val, pred):
    groups = {v: metrics(g, pred.loc[g.index]) for v, g in val.groupby('vertical')}
    return {'macro_f1': sum(row['f1'] for row in groups.values()) / len(groups),
            'categories': groups, 'overall': metrics(val, pred)}
