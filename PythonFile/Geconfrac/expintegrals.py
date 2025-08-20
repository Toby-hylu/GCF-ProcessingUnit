from .BaseDefs import Geconfrac
import numpy as np
import scipy.special as sp
import mpmath as mp
# --------------------------------------#------------------------------------- #
HALF_SQRTPI = np.sqrt(np.pi) / 2
M2_SQRTPI = 2 / np.sqrt(np.pi)
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class DawsonM(Geconfrac):               # D_minus(z)=exp(z^2) * erf(z)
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
class DawsonP(Geconfrac):               # D_plus(z)=exp(-z^2) * erfi(z)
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
class DawsonC(Geconfrac):               # D_comp(z)=exp(z^2) * erfc(z)
  def __init__(self, pq_scale: bool=False):
    super().__init__(
      a=lambda j, z: 2*j * (1-2*j)      ,
      b=lambda j, z: 4*j + 1 + 2*z**2   ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: z                  , 
      pq_scale=pq_scale                 ,
      name='Dawson Complementary'       ,
      baseline=lambda z: HALF_SQRTPI * sp.erfc(z) * np.exp(z**2),  
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class erf(Geconfrac):                   # erf(z)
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
class erfi(Geconfrac):                  # erfi(z)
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
# --------------------------------------#------------------------------------- #
class erfc(Geconfrac):                  # erfc(z)
  def __init__(self, 
    exp_func : callable                ,# function to estimate e^(z^2)
    pq_scale : bool=False
  ):
    super().__init__(
      a=lambda j, z: 2*j * (1-2*j)      ,
      b=lambda j, z: 4*j + 1 + 2*z**2   ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: M2_SQRTPI * z * exp_func(-z**2), 
      pq_scale=pq_scale                 ,
      name='erfc'                       ,
      baseline=sp.erfc                  ,  
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class exp_gamma(Geconfrac):             # exp(z) * gamma(s, z)
  def __init__(
    self                               ,# Args: 
    z: float=1                         ,# - upper of the integral
    pq_scale: bool=False               ,# - whether to scale down when computing
  )                                    :# Returns: None
    def exp_gamma_baseline(input_list): 
      output_list = []
      for i in input_list: 
        output_list.append(mp.gammainc(i, b=z) * np.exp(z))
      return np.array(output_list)

    def aj(j: int, s: complex): 
      if j % 2 == 1: 
        return -z * (s + j // 2)
      else: 
        return 0.5 * z * j
    super().__init__(
      a=aj                              ,
      b=lambda j, s: (s + j)            ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda s: np.pow(z, s)       , 
      pq_scale=pq_scale                 ,
      name='lower incomplete gamma'     ,
      baseline=exp_gamma_baseline       ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class exp_Gamma(Geconfrac):             # exp(z) * Gamma(s, z)
  def __init__(
    self                               ,# Args: 
    z: float=1                         ,# - upper of the integral
    pq_scale: bool=False               ,# - whether to scale down when computing
  )                                    :# Returns: None
    def exp_Gamma_baseline(input_list): 
      output_list = []
      for i in input_list: 
        output_list.append(mp.gammainc(i, a=z) * np.exp(z))
      return np.array(output_list)
    
    super().__init__(
      a=lambda j, s: j * (s - j)        ,
      b=lambda j, s: z - s + 2*j + 1    ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda s: np.pow(z, s)       , 
      pq_scale=pq_scale                 ,
      name='upper incomplete gamma'     ,
      baseline=exp_Gamma_baseline       ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class exp_Gamma_L(Geconfrac):           # exp(z) * Gamma(s, z), Laplace ver.
  def __init__(
    self                               ,# Args: 
    z: float=1                         ,# - upper of the integral
    pq_scale: bool=False               ,# - whether to scale down when computing
  )                                    :# Returns: None
    def exp_Gamma_baseline(input_list): 
      output_list = []
      for i in input_list: 
        output_list.append(mp.gammainc(i, a=z) * np.exp(z))
      return np.array(output_list)
    
    super().__init__(
      a=lambda j, s: (j+1) // 2 - s if j % 2 == 1 else j // 2,
      b=lambda j, s: 1 if j % 2 == 1 else z,
      output_fn=lambda p, q: q / p      ,
      beta=lambda s: np.pow(z, s)       , 
      pq_scale=pq_scale                 ,
      name='upper incomplete gamma'     ,
      baseline=exp_Gamma_baseline       ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class ratio_psi(Geconfrac):             # psi(m, z) / psi(m, z-1), works when |z|->infty
  def __init__(
    self                               ,# Args: 
    m: int=0                           ,# - order of psi
    pq_scale: bool=False               ,# - whether to scale down when computing
  )                                    :# Returns: None
    def ratio_psi_baseline(input_list): 
      output_list = []
      for i in input_list: 
        output_list.append(mp.psi(m, i) / mp.psi(m, i-1))
      return np.array(output_list)
    super().__init__(
      a=lambda j, z: -(z+j-1)**(2*m+2)  , 
      b=lambda j, z: (z+j-1)**(m+1) + (z+j)**(m+1), 
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: (z-1) ** (m+1)     , 
      pq_scale=pq_scale                 ,
      name='ratio psi'                  ,
      baseline=ratio_psi_baseline       ,
    )
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
class m_expint(Geconfrac):              # exp(z) * En(z)
  def __init__(
    self                               ,# Args: 
    n: complex=1                       ,# - order of the integral
    pq_scale: bool=False               ,# - whether to scale down when computing
  )                                    :# Returns: None
    def m_expint_baseline(input_list): 
      output_list = []
      for i in input_list: 
        output_list.append(mp.expint(n, i) * np.exp(i))
      return np.array(output_list)
    
    super().__init__(
      a=lambda j, z: -j * (n + j + 1)   ,
      b=lambda j, z: z + n + 2*j        ,
      output_fn=lambda p, q: q / p      ,
      beta=lambda z: 1                  , 
      pq_scale=pq_scale                 ,
      name='upper incomplete gamma'     ,
      baseline=m_expint_baseline        ,
    )
# --------------------------------------#------------------------------------- #