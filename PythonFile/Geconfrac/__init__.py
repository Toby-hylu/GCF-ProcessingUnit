# Brief description provided in notes
# unspecified range indicates it is for |z| < 1 near z = 0
# --------------------------------------#------------------------------------- #
from .BaseDefs import Geconfrac         # Generalized Continued Fraction
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
from .trigonometrics import expi        # exp (iz)
from .trigonometrics import tan         # tan (z)
from .trigonometrics import hatan       # tan (z/2)
from .trigonometrics import cot         # cot (z)
from .trigonometrics import hacot       # cot (z/2)
from .trigonometrics import sin         # sin (z)
from .trigonometrics import cos         # cos (z)
from .trigonometrics import sec         # sec (z)
from .trigonometrics import csc         # csc (z)
from .trigonometrics import versin      # versin (z)
from .trigonometrics import vercos      # vercos (z)
from .trigonometrics import coversin    # coversin (z)
from .trigonometrics import covercos    # covercos (z)
from .trigonometrics import exsec       # exsec (z)
from .trigonometrics import excsc       # excsc (z)
from .trigonometrics import arctan      # arctan (z)
from .trigonometrics import arccot      # arccot (z), for |z|>1
from .trigonometrics import m_arcsin    # arcsin (z) / sqrt(1-z^2)
from .trigonometrics import m_arccsc    # z * arcsin (z) / sqrt(z^2-1), for |z|>1
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
from .hyperbolics import exp            # exp (z)
from .hyperbolics import tanh           # tanh (z)
from .hyperbolics import hatanh         # tanh (z/2)
from .hyperbolics import coth           # coth (z)
from .hyperbolics import hacoth         # coth (z/2)
from .hyperbolics import sinh           # sinh (z)
from .hyperbolics import cosh           # cosh (z)
from .hyperbolics import sech           # sech (z)
from .hyperbolics import csch           # csch (z)
from .hyperbolics import versinh        # versinh (z)
from .hyperbolics import vercosh        # vercosh (z)
from .hyperbolics import coversinh      # coversinh (z)
from .hyperbolics import covercosh      # covercosh (z)
from .hyperbolics import exsech         # exsech (z)
from .hyperbolics import excsch         # excsch (z)
from .hyperbolics import artanh         # artanh (z)
from .hyperbolics import arcoth         # arcoth (z), for |z|>1
from .hyperbolics import m_arsinh       # arsinh (z) / sqrt(1+z^2)
from .hyperbolics import m_arcsch       # z * arcsch (z) / sqrt(1+z^2), for |z|>1
# --------------------------------------#------------------------------------ #
# --------------------------------------#-------- M(z)=(1-z)/(1+z) ---------- #
from .rationals import M2_rational      # M( M(z)^(-p) )
from .rationals import M1_rational      # M(z) ^ (-p)
from .rationals import M0_rational      # z ^ (-p), near z=1
from .rationals import M1_sqrt          # sqrt(M(z))
from .rationals import M0_sqrt          # sqrt(z), near z=1
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
from .expintegrals import DawsonM       # exp(z^2) * erf(z)
from .expintegrals import DawsonP       # exp(-z^2) * erfi(z)
from .expintegrals import DawsonC       # exp(z^2) * erfc(z), for |z|>1
from .expintegrals import erf           # erf (z)
from .expintegrals import erfi          # erfi (z)
from .expintegrals import erfc          # erfi (z), for |z|>1
from .expintegrals import exp_gamma     # exp(z) * gamma(z, 0, a)
from .expintegrals import exp_Gamma     # exp(z) * Gamma(z, a, inf)
from .expintegrals import exp_Gamma_L   # exp(z) * Gamma(z, a, inf), Laplace ver.
from .expintegrals import ratio_psi     # psi(m, z)/psi(m, z-1), for |z|>1
from .expintegrals import m_expint      # exp(z) * expint(n, z), for |z|>>1
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
from .FunctionDefs import ratioBessel
from .FunctionDefs import LnPlus
# --------------------------------------#------------------------------------- #