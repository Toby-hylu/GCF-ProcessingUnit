from typing import Callable
import numpy as np
from Mathtest import complex_ldexp, complex_frexp
""" ------------------------------------------------------------------------ """
""" Convergence State ------------------------------------------------------ """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class Convergence_State:
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    P_m1                               ,# - previous convergent numerator
    P_m2: complex=None                 ,# - previous previous numerator
    Q_m1: complex=None                 ,# - previous convergent denominator
    Q_m2: complex=None                 ,# - previous previous denominator
    use_scaling: bool=False            ,# - whether to scale P, Q down
  )                                    :# Returns: None 
    self.P_m1 = P_m1
    self.P_m2 = P_m2 if P_m2 is not None else np.full_like(P_m1, 1)
    self.Q_m1 = Q_m1 if Q_m1 is not None else np.full_like(P_m1, 1)
    self.Q_m2 = Q_m2 if Q_m2 is not None else np.full_like(P_m1, 0)
    self.use_scaling = use_scaling
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def update(                           # update the P, Q by recursive formula
    self                               ,# Args: 
    an                                 ,# - partial numerator of the iteration
    bn                                 ,# - partial denominator of the iteration
  )                                    :# Returns: updated Convergence_State
    P_next = bn * self.P_m1 + an * self.P_m2
    Q_next = bn * self.Q_m1 + an * self.Q_m2
    new_state = Convergence_State(P_next, self.P_m1, Q_next, self.Q_m1)
    if self.use_scaling: 
      new_state.scaling()
    return new_state
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __repr__(self):
    return f'P = ({self.P_m2, self.P_m1}, Q = ({self.Q_m2, self.Q_m1}))'
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_numerator(self):
    return self.P_m1
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_denominator(self):
    return self.Q_m1
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def scaling(self): 
    mant_pm1, expo_pm1 = complex_frexp(self.P_m1)
    mant_pm2, expo_pm2 = complex_frexp(self.P_m2)
    mant_qm1, expo_qm1 = complex_frexp(self.Q_m1)
    mant_qm2, expo_qm2 = complex_frexp(self.Q_m2)
    expo_bias = np.minimum(expo_pm2, expo_qm2)
    self.P_m1 = complex_ldexp(mant_pm1, expo_pm1 - expo_bias)
    self.P_m2 = complex_ldexp(mant_pm2, expo_pm2 - expo_bias)
    self.Q_m1 = complex_ldexp(mant_qm1, expo_qm1 - expo_bias)
    self.Q_m2 = complex_ldexp(mant_qm2, expo_qm2 - expo_bias)
    return self
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #

""" ------------------------------------------------------------------------ """
""" Generalized Continued Fraction ----------------------------------------- """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class Geconfrac: 
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    a        : Callable                ,# - partial numerator
    b        : Callable                ,# - partial denominator
    input_fn : Callable=lambda z: z    ,# - input function
    output_fn: Callable=lambda p,q: q/p,# - output function
    alpha    : Callable=lambda z: 1    ,# - scale factor of p_-1 and p0
    beta     : Callable=lambda z: 1    ,# - scale factor of q0
    pq_scale : bool    =False          ,# - whether to use scaling in state
    name     : str     =None           ,# - name of this GCF
    baseline : Callable=None           ,# - baseline function
  )                                    :# Returns: None 
    self.a = a
    self.b = b
    self.input_fn = input_fn
    self.output_fn = output_fn
    self.alpha = alpha
    self.beta = beta
    self.pq_scale = pq_scale
    self.name = name if name is not None else 'Unnamed'
    self.baseline = baseline
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def approximate(                      # approximate with GCF
    self                               ,# Args: 
    input                              ,# - input
    max_iter : int=4                   ,# - maximum iteration
    check_mid: bool=False              ,# - whether to check iteration results
  )                                    :# Returns: GCF(z)
    z = self.input_fn(input)
    state = Convergence_State(
      np.full_like(z, self.b(0, z))    ,# P_m1 = alpha(z) * b0
      P_m2=self.alpha(z)               ,# P_m2 = alpha(z)
      Q_m1=self.beta(z)                ,# Q_m1 = beta(z)
      use_scaling=self.pq_scale        ,#
    )
    mid = [self.output_fn(state.get_numerator(), state.get_denominator())]
    for j in range(1, max_iter+1):      # iteration
      aj = self.a(j, z)
      bj = self.b(j, z)
      state = state.update(aj, bj)
      mid.append(self.output_fn(state.get_numerator(), state.get_denominator()))
      # print(state)
    if check_mid: 
      return mid
    return mid[-1]
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #