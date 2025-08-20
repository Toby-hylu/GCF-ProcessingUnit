# This file provides GCF of trigonometric functions
from .BaseDefs import Geconfrac
import numpy as np
# --------------------------------------#------------------------------------- #
class expi(Geconfrac):                  # exp (iz)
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
class tan(Geconfrac):                   # tan (z)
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
class cot(Geconfrac):                   # cot (z)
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
class hatan(Geconfrac):                 # tan (z/2)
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
class hacot(Geconfrac):                 # cot (z/2)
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
class sin(Geconfrac):                   # sin (z)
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
class cos(Geconfrac):                   # cos (z)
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
class sec(Geconfrac):                   # sec (z)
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
class csc(Geconfrac):                   # csc (z)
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
class versin(Geconfrac):                # versin (z)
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
class vercos(Geconfrac):                # vercos (z)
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
class coversin(Geconfrac):              # coversin (z)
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
class covercos(Geconfrac):              # covercos (z)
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
class exsec(Geconfrac):                 # exsec (z)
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
class excsc(Geconfrac):                 # excsc (z)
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
class arctan(Geconfrac):                # arctan (z)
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
class m_arcsin(Geconfrac):              # arcsin (z) / sqrt(1-z^2)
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
# --------------------------------------#------------------------------------- #
class arccot(Geconfrac):                # arctan (z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: j ** 2             ,
      b=lambda j, z: z * (2*j + 1)      ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: 1                  , 
      pq_scale=pq_scale                 ,
      name='arccot'                     ,
      baseline=lambda z: np.atan(1/z)   ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class m_arccsc(Geconfrac):              # arccsc (z) / sqrt(1-z^2)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: j * ((-1)**j - j)  ,
      b=lambda j, z: z * (2*j + 1)      ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: 1                  , 
      pq_scale=pq_scale                 ,
      name='modified arcsin'            ,
      baseline=lambda z: z * np.asin(1/z) / np.sqrt(z**2-1),
    )
# --------------------------------------#------------------------------------- #