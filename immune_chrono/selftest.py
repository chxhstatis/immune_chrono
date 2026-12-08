"""Data-free analytic gates. No assertions disabled by -O; no filesystem writes."""
from itertools import permutations
from math import exp
import platform

import numpy as np
import scipy
from scipy.spatial.distance import cdist

from . import __version__, audit, baselines, flow, splits
from .seals import _parts


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def close(x, y, tol=1e-12):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.)


def reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('invalid input accepted')


def units():
    a = ['a','a','a','b','b','b']; b = ['x','x','y','x','y','y']; hold = splits.crossed_split((a,['b']), (b,['y']))
    close(hold.train, [0,1]); close(hold.test, [4,5]); close(hold.excluded,[2,3]); bad = splits.Partition(np.array([0,1,2,3]), np.array([4,5]), np.array([], dtype=int))
    reject(lambda: splits.validate(bad, a, b)); f = splits.group_folds(b, 2); close(f[::-1], splits.group_folds(b[::-1],2))
    for run in (splits.donor_split, splits.clone_split, splits.murcko_split):
        close(run(b, ['x']).test, [0,1,3])
    return dict(crossed_train=2, crossed_test=2, mixed_excluded=2)


def trends():
    a = np.array([[.4, -3., .8],[3., .4, .1],[0., 0., -2.]])
    stable = baselines.damped_schur(a); eig = np.linalg.eigvals(stable)
    close(np.sort(eig.real), [-2., -.001, -.001]); close(np.sort(eig.imag),[-3.,0.,3.]); close(baselines.damped_schur(np.array([[1.]])), [[-.001]])
    x = np.array([[4.],[6.]]); m = np.array([[2.],[4.],[8.]]); t = [0.,1.,3.]
    def pred(name,h,**kw): return baselines.predict(name,x,m,t,h,**kw)
    close(pred('Zero-Drift',4), x); close(pred('Train-Mean-Shift',4),x+8); close(pred('Hold-Last-Shift',2),x+2)
    close(pred('Hold-Last-Shift',2,hold='interpolate'),x+4); close(pred('Hold-Last-Shift',4),x+6)
    close(pred('LogTime-Mean-Shift',2),x+2+4*np.log(18/17)/np.log(19/17)); close(pred('Linear-ODE',4),x+8)
    close(pred('Damped-Stable-ODE',4),x*exp(-.004)+2*(-np.expm1(-.004))/.001)
    # Direct minimization using augmented design (independent of normal-equations implementation).
    design=np.array([[1.,0,0],[1,1,1],[1,3,9],[0,.1,0],[0,0,.1]]); coef=np.linalg.lstsq(design,np.r_[m[:,0],0,0],rcond=None)[0]
    close(pred('Quadratic-Shift',4),x+4*coef[1]+16*coef[2]); return dict(schur_max_real=float(eig.real.max()), baselines=len(baselines.NAMES))


def transport():
    rng = np.random.default_rng(37); mask = np.array([[1,1,0],[1,0,0],[1,1,1]],dtype=bool)
    x = rng.normal(size=(3,3,2)); phi = rng.normal(size=(3,4)); ch = flow.Field(flow.NAMES[-1],2,hidden=12,control_dim=4)
    v,g = ch(x,.2,mask,phi); close(v,0.,0.); close(g,0.,0.)
    end, logw = flow.rollout(ch,x,mask,control=phi); close(end[mask],x[mask],0.); close(flow.relative_weights(logw),mask/mask.sum(1,keepdims=True))
    h = rng.normal(size=(3,3,12)); att = flow.attention(h,h,mask); close(att[:,np.arange(3),np.arange(3)],0.,0.)
    close(att[0,0], [0,1,0],0.); close(att[1],0.,0.); close(att[2].sum(1),1.); close(att[0,2],0.,0.)
    changed = h.copy(); changed[1:] += 42; changed[0,2] -= 10; close(flow.attention(changed,changed,mask)[0],att[0],0.)
    ch.v.w[:] = rng.normal(size=ch.v.w.shape)*.1; before = ch(x,.4,mask,phi)[0]
    close(ch(x,.4,mask,phi+5)[0],before,0.) # specifically the control projection, even with a nonzero head
    ch.ctrl2.w[:] = .2; check(np.max(abs(ch(x,.4,mask,phi+5)[0] - ch(x,.4,mask,phi)[0])) > 1e-6, 'control branch disconnected')
    for name in flow.NAMES[:4]:
        f = flow.Field(name,2,hidden=12); f.v.w[:] = .1; v0,g = f(x,.2,mask); v1,_ = f(x,.7,mask)
        check(np.any(v0[mask] != 0.), 'velocity head disconnected'); close(g,0.,0.)
        if f.autonomous: close(v0,v1,0.)
        else: check(np.max(abs(v0-v1)) > 1e-6, 'missing clock')
        if f.g is not None:
            f.g.b[:] = .3; close(flow.rollout(f,x,mask)[1][mask],.3)
    for balanced in (True, False):
        src = np.array([[0.,0.],[1.,1.]]); dst = np.array([[2.,1.],[1.,0.],[-.2,3.]])
        def target(s): return flow.matching_targets(src,dst,balanced=balanced,draws=[.1,.9],fraction=s,dt=1.5)
        close(target(0.)[0],src); np.testing.assert_allclose(cdist(target(1.)[0], dst).min(1),0.,atol=1e-13)
        s = .4; step = 1e-5; smooth = target(s); plus,minus = target(s+step),target(s-step)
        close((plus[0]-minus[0])/(2*step*1.5),smooth[1],1e-8)
        close((np.log(plus[3])-np.log(minus[3]))/(2*step*1.5),smooth[2],1e-8)
        same = flow.matching_targets(src[:1],src[:1],balanced=balanced,draws=[.5],fraction=.4)
        close(same[1],0.); close(same[2],0.); close(same[3],1.)
    return dict(control_step0_identity=True, uniform_mass=True, same_unit_other_only=True, cone_derivatives=True)


def dissipative():
    rng=np.random.default_rng(43); f=flow.Field(flow.NAMES[-2],4,hidden=16)
    f.attractor[:] = [1e7,-3e6,4e6,-2e7]; f.center[:] = f.attractor-5.; f.scale=3.
    offset = np.array([[[-100,100,0,2],[1,-2,100,-99],[0,0,0,0]], [[20.01,-22,0,89],[8,-13,27,0],[2,6,-.1,0]]]); z=f.attractor+offset; mask=np.ones(z.shape[:2],dtype=bool)
    close(np.logaddexp(0.,f.kappa), .05); v,g=f.raw_heads(z,0.,mask); close(v,0.,0.); close(g,0.,0.)
    end,logw=flow.rollout(f,z,mask); err=float(np.max(abs(end-(f.attractor+exp(-.05)*offset))))
    check(err <= 1e-5, 'wrong step-0 physical contraction'); close(logw,0.,0.)
    f.v.w[:]=rng.normal(size=f.v.w.shape)*.09; f.v.b[:]=[7,-8,4,-5]; margins=[]; states=0
    for r0 in (offset,offset*.09):
        bound=max(np.abs(r0).max(),20.)
        def observe(point):
            nonlocal states
            states+=1; r=point-f.attractor; raw,_=f.raw_heads(point,0.,mask); v,_=f(point,0.,mask); branch=np.tanh(raw)
            close(v,branch-.05*r); check(0 < abs(branch).max() <= 1., 'componentwise cap violated')
            outside=abs(r)>20.; check(abs(r).max() <= bound+1e-5, 'escape from Lyapunov box')
            if outside.any():
                margin=float((-(r*v)[outside]).min()); check(margin>0., 'non-inward boundary'); margins.append(margin)
        observe(f.attractor+r0); flow.rollout(f,f.attractor+r0,mask,observe=observe)
    check(bool(margins), 'no out-of-box observations'); return dict(analytic_max_abs=err, min_inward_margin=min(margins), checked_states=states)


def metrics():
    a=audit.distribution_metrics([[0.,0.],[0.,0.]],[[3.,4.]],weight=[1,2]); close(a['Energy'],10.); close(a['Sinkhorn-W2'],5.)
    paired=audit.paired_inference({'a':2,'b':5},{'b':3,'a':0}); close([paired['ci_low'],paired['ci_high'],paired['p_two_sided']], [2,2,.5]); check(paired['draws']==10000,'bootstrap count')
    score=np.array([9.,5.,5.,5.,2.,1.,1.]); pos=np.array([0,0,1,0,1,0,1],dtype=bool); dtr=audit.identity_ties(score,2)
    close([dtr['Recall@1'],dtr['Recall@5'],dtr['MRR'],dtr['rank_percentile']], [0.,1.,(1/2+1/3+1/4)/3,2/3]); close(audit.identity_ties([1,1,1],1)['Recall@1'],1/3)
    actual=audit.class_ties(score,pos,k=2); exact=[]
    for middle in permutations([1,2,3]):
        for tail in permutations([5,6]):
            y=pos[[0,*middle,4,*tail]]; ranks=np.flatnonzero(y)+1
            auc=np.mean(np.flatnonzero(y)[:,None] < np.flatnonzero(~y)); exact.append([auc,np.mean(np.arange(1,4)/ranks),y[:2].any()])
    close([actual['AUROC'],actual['expected_AP'],actual['Hit@2']],np.mean(exact,0)); return dict(energy=a['Energy'],sinkhorn_w2=a['Sinkhorn-W2'],exact_tie_permutations=len(exact),paired_sign_flips=paired['sign_flips'])


def domain():
    rng=np.random.default_rng(2718); ref=rng.normal(size=(100,12)); ref[1]=ref[0]; ref[2]=ref[0]
    center, axes=audit.fit_pca(ref,12); close(axes.T@axes,np.eye(12)); check((axes[np.abs(axes).argmax(0),np.arange(12)]>=0.).all(),'PCA sign')
    scores=(ref-center)@axes; model=audit.Support(scores,k=10); dist=cdist(scores,scores); np.fill_diagonal(dist,np.inf)
    close(model.knn99,np.quantile(np.sort(dist,axis=1)[:,9],.99)); q=np.zeros((3,12)); q[1,-1]=model.high[-1]+1.; q[2,:]=1e4
    flags=model.flags(q); check(not any(col[0] for col in flags.values()),'center unexpectedly outside')
    check(flags['box_all'][1] and not flags['box_first10'][1] and all(col[2] for col in flags.values()), 'marginal or far-query boundary wrong')
    eq=np.zeros((1,12)); eq[0,0]=model.high[0]; check(not model.flags(eq)['box_all'][0], 'expected inclusive quantile box')
    ref1=np.arange(11.)[:,None]; mod=audit.Support(ref1,k=10); close(mod.knn99,10.); close(mod.mahal99,mod.mahal(ref1[:1])[0]); edge=mod.flags([[-1.],[0.]])
    check(not edge['knn'][0] and not edge['mahalanobis'][1], 'strict distance threshold violated')
    return dict(self_excluded=True, tied_reference_sites=True, boundary_inclusive=True, standalone_rank=12)


def run():
    for path in ('../x','/absolute','d/../../x','a//b','link/../b','C:/other','a\\b',''):
        reject(lambda: _parts(path))
    return dict(passed=True, package=__version__, scope='synthetic CPU FP64 only', python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, splits=units(), baselines=trends(), flow=transport(),
                wp2_dissipativity=dissipative(), audit=metrics(), ood=domain())
