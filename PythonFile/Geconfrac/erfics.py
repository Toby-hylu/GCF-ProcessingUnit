from .BaseDefs import Geconfrac
import numpy as np
import scipy.special as sp
# --------------------------------------#------------------------------------- #
HALF_SQRTPI = np.sqrt(np.pi) / 2
M2_SQRTPI = 2 / np.sqrt(np.pi)
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class Dawson_m_Geconfrac(Geconfrac):    # D_minus(z)=exp(z^2) * erf(z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: (-1)**j * 2*j * z**2,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='Dawson Minus'               ,
      baseline=lambda z: HALF_SQRTPI * sp.erf(z) * np.exp(z**2),  
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class Dawson_p_Geconfrac(Geconfrac):    # D_plus(z)=exp(-z^2) * erfi(z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -(-1)**j * 2*j * z**2,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='Dawson Plus'                ,
      baseline=lambda z: HALF_SQRTPI * sp.erfi(z) * np.exp(-z**2),  
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class erf_Geconfrac(Geconfrac):         # erf(z)
  def __init__(self, 
    exp_func : callable                ,# function to estimate e^(-z^2)
    pq_scale : bool=False
  ):
    super().__init__(
      a=lambda j, z: (-1)**j * 2*j * z**2,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: M2_SQRTPI * z * exp_func(-z**2), 
      pq_scale=pq_scale                 ,
      baseline=sp.erf                   ,  
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class erfi_Geconfrac(Geconfrac):        # erfi(z)
  def __init__(self, 
    exp_func : callable                ,# function to estimate e^(z^2)
    pq_scale : bool=False
  ):
    super().__init__(
      a=lambda j, z: -(-1)**j * 2*j * z**2,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: M2_SQRTPI * z * exp_func(z**2),
      pq_scale=pq_scale                 ,
      baseline=sp.erfi                  ,  
    )
# --------------------------------------#------------------------------------- #