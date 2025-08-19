import numpy as np
# --------------------------------------#------------------------------------- #
def complex_ldexp(                      # new_complex = 2 ** expo * complex
  z   : complex                        ,# - original complex
  expo: int                            ,# - scaling expo
)                                      :# Returns: new_complex
  mant_r, expo_r = np.frexp(z.real)
  mant_i, expo_i = np.frexp(z.imag)
  z_scaled_r = np.ldexp(mant_r, expo_r + expo)
  z_scaled_i = np.ldexp(mant_i, expo_i + expo)
  z_scaled = z_scaled_r + 1j * z_scaled_i
  return z_scaled
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def complex_frexp(z: complex)          :# complex = 2 ** expo * complex'
  mant_r, expo_r = np.frexp(z.real)
  mant_i, expo_i = np.frexp(z.imag)
  expo_bias = np.minimum(expo_r, expo_i)
  z_scaled_r = np.ldexp(mant_r, expo_r - expo_bias)
  z_scaled_i = np.ldexp(mant_i, expo_i - expo_bias)
  z_scaled = z_scaled_r + 1j * z_scaled_i
  return z_scaled, expo_bias
# --------------------------------------#------------------------------------- #