from .BaseDefs import Geconfrac
import numpy as np
# --------------------------------------#------------------------------------- #
def spemob(                             # M(z) = (1-z) / (1+z), special mobius
  z: complex                            # input
) -> complex                           :# output
  return (1-z) / (1+z)
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class M2_rational_Geconfrac(Geconfrac): # M(M(z)^(-a))
  def __init__(self, pwr, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2 * (pwr**2 - j**2),
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: pwr * z            , 
      pq_scale=pq_scale                 ,
      name='M2 rational'                ,
      baseline=lambda z: spemob(np.pow(spemob(z), -pwr)),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class M1_rational_Geconfrac(Geconfrac): # M(z)^(-a)
  def __init__(self, pwr, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: z ** 2 * (pwr**2 - j**2),
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: (p+q) / (p-q), 
      beta=lambda z: pwr * z            , 
      pq_scale=pq_scale                 ,
      name='M rational'                 ,
      baseline=lambda z: np.pow(spemob(z), -pwr),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class M0_rational_Geconfrac(Geconfrac): # z^(-a)
  def __init__(self, pwr, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: (1-z)**2 * (pwr**2 - j**2),
      b=lambda j, z: (2*j+1) * (1+z)    ,
      output_fn=lambda p, q: (p+q) / (p-q), 
      beta=lambda z: pwr * (1-z)        , 
      pq_scale=pq_scale                 ,
      name='M0 rational'                ,
      baseline=lambda z: np.pow(z, -pwr),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class M1_sqrt_Geconfrac(Geconfrac):     # sqrt(M(z))
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z**2              ,
      b=lambda j, z: 2                  ,
      output_fn=lambda p, q: (p+q) / (p-q), 
      beta=lambda z: -z                 , 
      pq_scale=pq_scale                 ,
      name='M1 sqrt'                    ,
      baseline=lambda z: np.sqrt(spemob(z)),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class M0_sqrt_Geconfrac(Geconfrac):     # sqrt(z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -(1-z)**2          ,
      b=lambda j, z: 2 * (1+z)          ,
      output_fn=lambda p, q: (p+q) / (p-q), 
      beta=lambda z: (z-1)              , 
      pq_scale=pq_scale                 ,
      name='M0 sqrt'                    ,
      baseline=lambda z: np.sqrt(z)     ,
    )
# --------------------------------------#------------------------------------- #