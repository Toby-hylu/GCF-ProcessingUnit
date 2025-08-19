# This file provides GCF of trigonometric functions
from .BaseDefs import Geconfrac
import numpy as np
# --------------------------------------#------------------------------------- #
class expi_Geconfrac(Geconfrac):        # exp (iz)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p + 1j*q) / (p - 1j*q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='expi'                       ,
      baseline=lambda z: np.exp(1j*z)   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class tan_Geconfrac(Geconfrac):         # tan (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='tan'                        ,
      baseline=np.tan                   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class cot_Geconfrac(Geconfrac):         # cot (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q:  p / q     ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='cot'                        ,
      baseline=lambda z: 1 / np.tan(z)  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class hatan_Geconfrac(Geconfrac):       # tan (z/2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='half-angle tan'             ,
      baseline=lambda z: np.tan(0.5*z)  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class hacot_Geconfrac(Geconfrac):       # cot (z/2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: p / q      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='half-angle cot'             ,
      baseline=lambda z: 1.0/np.tan(0.5*z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class sin_Geconfrac(Geconfrac):         # sin (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: 2*p*q / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='sin'                        ,
      baseline=lambda z: np.sin(z)      ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class cos_Geconfrac(Geconfrac):         # cos (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2-q**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='cos'                        ,
      baseline=lambda z: np.cos(z)      ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class sec_Geconfrac(Geconfrac):         # sec (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2+q**2) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='sec'                        ,
      baseline=lambda z: 1.0 / np.cos(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class csc_Geconfrac(Geconfrac):         # csc (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (p**2+q**2) / (2*p*q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='csc'                        ,
      baseline=lambda z: 1.0 / np.sin(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class versin_Geconfrac(Geconfrac):      # versin (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*q**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='versin'                     ,
      baseline=lambda z: 1.0 - np.cos(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class vercos_Geconfrac(Geconfrac):      # vercos (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*p**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='vercos'                     ,
      baseline=lambda z: 1.0 + np.cos(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class coversin_Geconfrac(Geconfrac):    # coversin (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: ((p-q)**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='coversin'                   ,
      baseline=lambda z: 1.0 - np.sin(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class covercos_Geconfrac(Geconfrac):    # covercos (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: ((p+q)**2) / (p**2+q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='covercos'                   ,
      baseline=lambda z: 1.0 + np.sin(z),
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class exsec_Geconfrac(Geconfrac):       # exsec (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: (2*q**2) / (p**2-q**2),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='exsec'                      ,
      baseline=lambda z: 1 / np.cos(z) - 1,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class excsc_Geconfrac(Geconfrac):       # excsc (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: -z ** 2            ,
      b=lambda j, z: 4*j + 2            ,
      output_fn=lambda p, q: ((p-q)**2) / (2*p*q),
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='excsc'                      ,
      baseline=lambda z: 1 / np.sin(z) - 1,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class arctan_Geconfrac(Geconfrac):      # arctan (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: (j*z) ** 2         ,
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='arctan'                     ,
      baseline=np.atan                  ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class m_arcsin_Geconfrac(Geconfrac):    # arcsin (z) / sqrt(1-z^2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: j* z**2 * ((-1)**j - j),
      b=lambda j, z: 2*j + 1            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='modified arcsin'            ,
      baseline=lambda z: np.asin(z) / np.sqrt(1-z**2),
    )
# --------------------------------------#------------------------------------- #