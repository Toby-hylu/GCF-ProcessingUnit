# This file provides GCF of hyperbolic functions
from .BaseDefs import Geconfrac
import numpy as np
# --------------------------------------#------------------------------------- #
class exp_Geconfrac(Geconfrac):         # exp (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p+q) / (p-q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='exp'                        ,
      baseline=np.exp                   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class tanh_Geconfrac(Geconfrac):        # tanh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='tanh'                       ,
      baseline=np.tanh                  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class coth_Geconfrac(Geconfrac):        # coth (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: p / q      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='coth'                       ,
      baseline=lambda z: 1/np.tanh(z)   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class hatanh_Geconfrac(Geconfrac):      # tanh (z/2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  ,
      pq_scale=pq_scale                 ,
      name='half-input tanh'            ,
      baseline=lambda z: np.tanh(0.5*z) ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class hacoth_Geconfrac(Geconfrac):      # coth (z/2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: p / q      ,
      beta=lambda z: z                  ,
      pq_scale=pq_scale                 ,
      name='half-input coth'            ,
      baseline=lambda z: 1/np.tanh(0.5*z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class sinh_Geconfrac(Geconfrac):        # sinh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*p*q) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='sinh'                       ,
      baseline=np.sinh                  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class cosh_Geconfrac(Geconfrac):        # cosh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2+q**2) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='cosh'                       ,
      baseline=np.cosh                  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class sech_Geconfrac(Geconfrac):        # sech (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2-q**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='sech'                       ,
      baseline=lambda z: 1 / np.cosh(z) ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class csch_Geconfrac(Geconfrac):        # csch (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2-q**2) / (2*p*q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='csch'                       ,
      baseline=lambda z: 1 / np.sinh(z) ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class versinh_Geconfrac(Geconfrac):     # versinh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*q**2) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='versinh'                    ,
      baseline=lambda z: np.cosh(z)-1   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class vercosh_Geconfrac(Geconfrac):     # vercosh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*p**2) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='vercosh'                    ,
      baseline=lambda z: np.cosh(z)+1   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class coversinh_Geconfrac(Geconfrac):   # coversinh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*p*q) / (p**2-q**2) - 1,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='coversinh'                  ,
      baseline=lambda z: np.sinh(z)-1   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class covercosh_Geconfrac(Geconfrac):   # covercosh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*p*q) / (p**2-q**2) + 1,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='covercosh'                  ,
      baseline=lambda z: np.sinh(z)+1   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class exsech_Geconfrac(Geconfrac):      # exsech (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*q**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='exsech'                     ,
      baseline=lambda z: 1-1/np.cosh(z) ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class excsch_Geconfrac(Geconfrac):      # excsch (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2             ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: 1 - (p**2-q**2) / (2*p*q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='excsch'                     ,
      baseline=lambda z: 1-1/np.sinh(z) ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class artanh_Geconfrac(Geconfrac):      # artanh (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -(j*z) ** 2        ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='artanh'                     ,
      baseline=np.atanh                 ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class m_arsinh_Geconfrac(Geconfrac):    # arsinh (z) / sqrt(1+z^2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: j* z**2 * (j - (-1)**j),
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='modified arsinh'            ,
      baseline=lambda z: np.asinh(z) / np.sqrt(1+z**2),
    )
# --------------------------------------#------------------------------------- #