from .BaseDefs import Geconfrac
import numpy as np
import mpmath as mp
# --------------------------------------#------------------------------------- #
class exp_gamma_Geconfrac(Geconfrac):   # exp(z) * gamma(s, z)
  def __init__(self, z: float=1, pq_scale: bool=False):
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
class exp_Gamma_Geconfrac(Geconfrac):   # exp(z) * Gamma(s, z)
  def __init__(self, z: float=1, pq_scale: bool=False):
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
class exp_Gamma_L_Geconfrac(Geconfrac): # exp(z) * Gamma(s, z), Laplace ver.
  def __init__(self, z: float=1, pq_scale: bool=False):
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