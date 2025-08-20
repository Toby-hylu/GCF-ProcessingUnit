from .BaseDefs import Geconfrac
import numpy as np
import scipy.special as sp
# --------------------------------------#------------------------------------- #
class ratioBessel(Geconfrac):           # J(b;z) / J(b-1;z)
  def __init__(self, b, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 2*(b+j)            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      baseline=lambda z: sp.jv(v, z) / sp.jv(v-1, z), 
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class LnPlus(Geconfrac):                # ln (1+z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -(j*z)**2          ,
      b=lambda j, z: (2+z)*(2*j+1)      ,
      output_fn=lambda p,q: 2*q/p       ,
      beta=lambda z: z                  ,
      pq_scale=pq_scale                 ,
    )
# --------------------------------------#------------------------------------- #