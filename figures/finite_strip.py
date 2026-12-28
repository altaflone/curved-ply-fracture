"""Exact crack opening and energy of a uniform strip at finite strain for a general fibre law (Appendix C)."""
import numpy as np
from scipy.optimize import brentq
def solution(law, E1, nu, XT, G, l, npts=400):
    """nu = nu12*nu21. Returns a function P -> (stress at the crack, phi_max, opening, crack energy per area)."""
    et = np.linspace(0, .0205, 6001); St = law.S(et); W = law.W(et); Ut = et*St-W; e = lambda s: np.interp(s, St, et); U = lambda s: np.interp(s, St, Ut)
    Uc = float(U(XT)); a = 2*G/(np.pi*l*Uc); B = G/(np.pi*l); om = lambda p: (1-p)**2/((1-p)**2+a*p*(1-p/2))
    def state(p, P):
        iw = 1/om(p); S = np.full_like(np.asarray(p, float), P)
        for _ in range(60): S = P/np.sqrt(1+2*(e(S)*iw-nu*S/E1))
        E = e(S)*iw-nu*S/E1; return S, E, S*E-U(S)*iw+nu*S**2/(2*E1)-P*np.sqrt(1+2*E)
    def at(P):
        g0 = state(np.array(0.), P)[2]; f = lambda p: float(state(np.array(p), P)[2]-g0+B*(2*p-p*p)); s = np.linspace(1e-4, .9999, 1500); v = np.array(state(s, P)[2]-g0+B*(2*s-s*s)); i = np.argmax(v <= 0); pm = brentq(f, s[i-1], s[i], xtol=1e-14)
        x, w = np.polynomial.legendre.leggauss(npts); t = (x+1)*np.pi/4; p = pm*np.sin(t)**2; J = pm*2*np.sin(t)*np.cos(t)*w*np.pi/4
        S, E, g = state(p, P); dp = np.sqrt((g-g0+B*(2*p-p*p))/(B*l*l)); return float(state(np.array(pm), P)[0]), pm, 2*np.sum((E-(e(S)-nu*S/E1))/dp*J), 2*B*np.sum((2*p-p*p+l*l*dp*dp)/dp*J)
    return at
