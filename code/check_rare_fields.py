"""Exact finite tests for the DGFF paper. Python standard library only.

Run with python3 -B check_rare_fields.py in a directory for the output.
No network, stochastic input, plotting, data file or symbolic package.
The negative controls are deliberately incorrect constructions.
"""
from fractions import Fraction as Q
from itertools import product
from math import ceil
import csv
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('The exact checks require assertions.')
zero = Q(0)
c0 = Q(1, 4)
kappa = Q(1, 50)
weak = (Q(1, 5), Q(1, 20), Q(1, 50))
shifts = ((1, 0), (0, 1), (-1, 0), (0, -1))

def add(x, y):
    return x[0]+y[0], x[1]+y[1]

def sub(x, y):
    return x[0]-y[0], x[1]-y[1]

def sides(x, y):
    if x > y:
        return sides(y, x)
    if y[0] == x[0]+1 and y[1] == x[1]:
        return 1, x, (x[0], x[1]-1)
    assert y == (x[0], x[1]+1)
    return -1, x, (x[0]-1, x[1])

def edge(x, y, face):
    sig, f, h = sides(x, y)
    return c0+sig*(face(f)+face(h))/2

def pface(q, p, z):
    axis, phase = divmod(p, 2)
    return (1 if axis == 0 else -1)*q*(3 if z[axis] % 2 == phase else -1)

def pat(a, p):
    return lambda x, y: edge(x, y, lambda z: pface(c0-a, p, z))

def edge_checks():
    local = taper = ctrl = mismatch = alternate = 0
    for a in weak:
        q = c0-a
        W = ceil(3*q/(kappa*a))
        h = 2*a*(1-3*a)/(1-2*a)
        assert a*h < c0*c0 and h/a < 2
        assert 4*h < 9*(1-kappa)**2*a
        # All values that any untapered face can take, plus absence.
        values = sorted(set([zero]+[pface(q, p, (0,0)) for p in range(4)]))
        for u in product(values, repeat=4):
            g = dict(zip(((0,0), (-1,0), (-1,-1), (0,-1)), u))
            assert sum(edge((0,0), y, g.__getitem__) for y in shifts) == 1
            local += 1
            # Deliberately remove the orientation sign.
            if sum(c0+(g[sides((0,0),y)[1]]+g[sides((0,0),y)[2]])/2
                   for y in shifts) != 1:
                mismatch += 1
        for p in range(4):
            for x in product(range(2), repeat=2):
                vals = [pat(a,p)(x, add(x,y)) for y in shifts]
                assert sorted(vals) == [a,a,a,1-3*a]
                assert vals[p//2]+vals[p//2+2] == 1-2*a
                alternate += 1
            for axis in range(2):
                sig, f, f1 = sides((0,0), shifts[axis])
                x, y = pface(q,p,f), pface(q,p,f1)
                # Same winner. Adjacent distance levels differ by at most one.
                for k in range(1,W+1):
                    for n in range(max(1,k-1),min(k+1,W)+1):
                        val = c0+sig*(k*x+n*y)/(2*W)
                        assert val >= (1-kappa)*a
                        taper += 1
                # Distinct winners or no neighbor. Both face levels are 1/W.
                for y in values:
                    assert c0+sig*(x+y)/(2*W) >= (1-kappa)*a
                    taper += 1
                # Control. An abrupt termination, no taper.
                if c0+sig*x/2 <= 0:
                    ctrl += 1
    assert ctrl and mismatch
    return local, alternate, taper, ctrl, mismatch

def mat_inv(M):
    n = len(M)
    A = [r[:]+[Q(i==j) for j in range(n)] for i,r in enumerate(M)]
    for k in range(n):
        w = A[k][k]
        assert w > 0
        A[k] = [v/w for v in A[k]]
        for i in range(n):
            if i == k or not A[i][k]:
                continue
            t = A[i][k]
            A[i] = [a-t*b for a,b in zip(A[i], A[k])]
    assert all(A[i][j] == (i==j) for i in range(n) for j in range(n))
    return [r[n:] for r in A]

def dirichlet(box, c):
    return [[sum(c(x,add(x,y)) for y in shifts) if x == z else
             -c(x,z) if sub(x,z) in shifts else zero for z in box] for x in box]

def mv(M,v):
    return [sum(a*b for a,b in zip(r,v)) for r in M]

def dot(u,v):
    return sum(x*y for x,y in zip(u,v))

def fields():
    # Two 3 by 3 boxes separated by a column of the full domain.
    # Conditional expectations from that column must give the remainder.
    whole = list(product(range(7),range(3)))
    ind = {x:i for i,x in enumerate(whole)}
    bound = [(3,y) for y in range(3)]
    boxes = [list(product(range(k,k+3),range(3))) for k in (0,4)]
    for a in weak:
        for p in range(4):
            c = pat(a,p)
            M = dirichlet(whole,c)
            G = mat_inv(M)
            G0 = [r[:] for r in G]
            for box in boxes:
                D = dirichlet(box,c)
                V = mat_inv(D)
                for i,x in enumerate(box):
                    for j,y in enumerate(box):
                        G0[ind[x]][ind[y]] -= V[i][j]
                # A plateau need not be radial for the projection identity.
                # Five sites have identical plateau value, the corners have 1/2.
                psi = [Q(1) if z[0]%4==1 or z[1]==1 else Q(1,2) for z in box]
                d = mv(D,psi)
                scalar = 1/dot(psi,d)
                R = [[V[i][j]-psi[i]*psi[j]*scalar for j in range(9)]
                     for i in range(9)]
                assert mv(R,d)==[0]*9 and mv(V,d)==psi
                for i,j in product(range(9),repeat=2):
                    if psi[i] == psi[j] == 1:
                        assert R[i][i]+R[j][j]-2*R[i][j] == V[i][i]+V[j][j]-2*V[i][j]
            gbb = mat_inv([[G[ind[x]][ind[y]] for x in bound] for y in bound])
            C = [[G[ind[x]][ind[y]] for y in bound] for x in whole]
            W = [mv(gbb,r) for r in C]
            assert G0 == [[dot(r,v) for v in C] for r in W]
            source = (1,1)
            sink = (5,1)
            v = [G[ind[source]][j]-G[ind[sink]][j] for j in range(len(whole))]
            charge = [Q(int(x==source)-int(x==sink)) for x in whole]
            assert mv(M,v) == charge
            def voltage(x):
                return v[ind[x]] if x in ind else zero
            cost = zero
            for x in whole:
                for z in shifts:
                    y = add(x,z)
                    if y in ind and y < x:
                        continue
                    current = c(x,y)*(voltage(x)-voltage(y))
                    cost += current**2/c(x,y)
            assert cost == dot(charge,v)
            coarse = G0[ind[source]][ind[source]]+G0[ind[sink]][ind[sink]]-2*G0[ind[source]][ind[sink]]
            # Eliminate the two flanking columns in a three-column block.
            # For column operator D, center values f and boundary g,
            # (D^2 - (s^2+t^2)I) f = st g. It is invariant under s <-> t.
            # Test every entry of this operator identity independently.
            for inner,near,far in [(1,2,0),(5,4,6)]:
                ids = [ind[inner,y] for y in range(3)]
                op = [[M[ii][jj] for jj in ids] for ii in ids]
                s1 = c((inner,0),(near,0))
                t1 = c((inner,0),(far,0))
                assert c((near,0),(3,0)) == t1
                for k0 in range(3):
                    center = [W[ii][k0] for ii in ids]
                    rhs = [s1*t1*Q(i==k0) for i in range(3)]
                    lhs = [x-(s1*s1+t1*t1)*y for x,y in zip(mv(op,mv(op,center)),center)]
                    assert lhs == rhs
            assert all(C[ind[1,y]] == C[ind[5,y]] for y in range(3)), (p, a)
            assert coarse == 0 and cost > 0, (a,p,coarse)
            other = (5, 0)
            w = G0[ind[source]][ind[source]]+G0[ind[other]][ind[other]]-2*G0[ind[source]][ind[other]]
            assert w > 0
            yield [str(a),p,str(cost),str(coarse),str(scalar)]

def curl_test():
    # Curl rule matches horizontal upper-minus-lower and vertical left-minus-right.
    def f(x):
        return (17*x[0]**2+3*x[0]*x[1]+29*x[1]**3) % 31
    def cur(x,y,correct=True):
        if x>y:
            return -cur(y,x,correct)
        sig,i,j = sides(x,y)
        return (sig if correct else 1)*(f(i)-f(j))
    wrong = 0
    for x in product(range(-8,9),repeat=2):
        assert sum(cur(x,add(x,y)) for y in shifts) == 0
        wrong += int(bool(sum(cur(x,add(x,y),False) for y in shifts)))
    assert wrong>0
    return 17**2, wrong

def main():
    print('site, paired, taper, abrupt nonpositive, missing-sign failures', *edge_checks())
    print('curl divergences checked, wrong-sign failures', *curl_test())
    data = list(fields())
    print('Dirichlet and plateau networks',len(data))
    print('first row',data[0])
    print('exact central-column cancellations',sum(Q(r[3])==0 for r in data))
    p = Path(sys.argv[1] if len(sys.argv)>1 else 'rare_exact.csv')
    with p.open('w',newline='',encoding='utf-8') as h:
        w = csv.writer(h,lineterminator='\n')
        w.writerow(['weak_c','phase','dipole_variance','coarse_variance','shift_variance'])
        w.writerows(data)
if __name__=='__main__':
    main()
