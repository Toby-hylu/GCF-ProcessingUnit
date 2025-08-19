import numpy as np
""" ------------------------------------------------------------------------ """
""" Domain ----------------------------------------------------------------- """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class RandDomain: 
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    r_inner   : float  =0.0            ,# - r of inner super-circle
    r_outer   : float  =1.0            ,# - r of outer super-circle
    arg_min   : float  =-np.pi         ,# - minimum theta
    arg_max   : float  =np.pi          ,# - maximum theta
    p         : float  =1.0            ,# - L_p distance
    size      : int    =1              ,# - size of output list
    scale_real: float  =1.0            ,# - scale at real axis
    scale_imag: float  =1.0            ,# - scale at imag axis
    rotate    : float  =0.0            ,# - angle of rotation (/rad)
    center    : complex=0+0j           ,# - bias center of the domain
  )                                    :# Returns: None
    self.r_inner = r_inner
    self.r_outer = r_outer
    self.arg_min = arg_min
    self.arg_max = arg_max
    self.p = p
    self.reci_p = 1.0 / p if p != float('inf') else 0.0
    self.size = size
    self.scale_real = scale_real
    self.scale_imag = scale_imag
    self.rotate = rotate
    self.center = center
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _generate_coordinate(             # generate random coordinates
    self                               ,# Args: None
  ) -> list                            :# Returns: list of radius, angle
    r = np.pow(np.random.uniform(
      np.pow(self.r_inner, self.p)     , 
      np.pow(self.r_outer, self.p)     , 
      size=self.size                   ,
    ), self.reci_p), 
    a = np.random.uniform(
      self.arg_min                     , 
      self.arg_max                     , 
      size=self.size                   ,
    )
    return r, a
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _getpoints(                       # generate r * e^(ia) * (|cos a|^p + |sin a|^p)^(-1/p)
    self                               ,# Args: 
    r                                  ,# - radius
    a                                  ,# - angle
  ) -> list                            :# Returns: list of coefficients (real)
    return r * np.exp(1j * a) * np.pow(
      np.pow(np.abs(np.cos(a)), self.p) + np.pow(np.abs(np.sin(a)), self.p), 
      -self.reci_p
    )
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _random_normalized(               # uniform random in the normalized domain
    self                               ,# Args   : None
  ) -> list                            :# Returns: list of complex numbers
    r, a = self._generate_coordinate()
    return self._getpoints(r, a)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _transform(                       # scale and rotate
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: z_transformed
    z_scaled = self.scale_real * z_origin.real + 1j * self.scale_imag * z_origin.imag
    z_transformed = (z_scaled + self.center) * np.exp(1j * self.rotate)
    return z_transformed
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _inverse_transform(               # rotate back and scale down
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: z_transformed
    z_rotated = z_origin * np.exp(-1j * self.rotate) - self.center
    z_transformed = z_rotated.real / self.scale_real + 1j * z_rotated.imag / self.scale_imag
    return z_transformed
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def rand(                             # random in the strectched and rotated domain
    self                               ,# Args: 
  )                                    :# Returns: scaled and rotated random
    return self._transform(self._random_normalized())
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def __call__(self)                   :# call as rand
    return self.rand()
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def get_intervals(                    # get the intervals on real, imag axis
    self                               ,# Args: None
  ) -> (float, float, float, float)    :# Returns: two intervals
    LeftBelow = self._transform( -self.r_outer - 1j*self.r_outer )
    LeftAbove = self._transform( -self.r_outer + 1j*self.r_outer )
    RightBelow = self._transform( self.r_outer - 1j*self.r_outer )
    RightAbove = self._transform( self.r_outer + 1j*self.r_outer )
    rmin = min(
      min(LeftBelow.real, RightBelow.real), 
      min(LeftAbove.real, RightAbove.real)
    )
    rmax = max(
      max(LeftBelow.real, RightBelow.real), 
      max(LeftAbove.real, RightAbove.real)
    )
    imin = min(
      min(LeftBelow.imag, RightBelow.imag), 
      min(LeftAbove.imag, RightAbove.imag)
    )
    imax = max(
      max(LeftBelow.imag, RightBelow.imag), 
      max(LeftAbove.imag, RightAbove.imag)
    )
    return rmin, rmax, imin, imax
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def including(                        # judge if the point is included in domain
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: list of True, False
    z_inv = self._inverse_transform(z_origin)
    under_outer = (np.pow(z_inv.real, self.p) + np.pow(z_inv.imag, self.p) \
      < np.pow(self.r_outer, self.p))
    over_inner = (np.pow(z_inv.real, self.p) + np.pow(z_inv.imag, self.p) \
      >= np.pow(self.r_inner, self.p))
    angle = np.angle(z_inv)
    arg_fit = (angle >= self.arg_min) & (angle < self.arg_max)
    return under_outer & over_inner & arg_fit
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
""" ------------------------------------------------------------------------ """
""" Square Domain ---------------------------------------------------------- """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class SquareDomain(RandDomain):         # Square domain
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args: 
    side_min  : float  =0.0            ,# - side length of the inner square
    side_max  : float  =1.0            ,# - side length of the outer square
    size      : int    =1              ,# - size of output list
    scale_real: float  =1.0            ,# - scale at real axis
    scale_imag: float  =1.0            ,# - scale at imag axis
    rotate    : float  =0.0            ,# - angle of rotation (/rad)
    center    : complex=0+0j           ,# - bias center of the domain
  )                                    :# Returns: None
    super().__init__(
      r_inner   =side_min              ,
      r_outer   =side_max              ,
      arg_min   =0                     ,
      arg_max   =2 * np.pi             ,
      p         =float('inf')          ,
      size      =size                  , 
      scale_real=scale_real            ,
      scale_imag=scale_imag            ,
      rotate    =rotate                , 
      center    =center                , 
    )
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _generate_coordinate(             # generate random coordinate
    self                               ,# Args: None
  ) -> list                            :# Returns: list of x, y
    sign_x = np.random.choice([-1, 1], size=self.size, p=[0.5, 0.5])
    x = np.random.uniform(
      self.r_inner                     , 
      self.r_outer                     , 
      size=self.size                   ,
    ) * sign_x
    sign_y = np.random.choice([-1, 1], size=self.size, p=[0.5, 0.5])
    y = np.random.uniform(
      self.r_inner                     , 
      self.r_outer                     , 
      size=self.size                   ,
    ) * sign_y
    return x, y
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _getpoints(                      # generate (|cos a|^p + |sin a|^p)^(-1/p)
    self                               ,# Args: 
    x                                  ,# - x-axis
    y                                  ,# - y-axis
  ) -> list                            :# Returns: list of (x, y)
    return x + 1j * y
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def including(                        # judge if the point is included in domain
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: list of True, False
    z_inv = self._inverse_transform(z_origin)
    x_in = (np.abs(z_inv.real) >= self.r_inner ) & (np.abs(z_inv.real) < self.r_outer)
    y_in = (np.abs(z_inv.imag) >= self.r_inner ) & (np.abs(z_inv.imag) < self.r_outer)
    return x_in & y_in
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
""" ------------------------------------------------------------------------ """
""" Disk Domain ------------------------------------------------------------ """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class DiskDomain(RandDomain):
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:
    radius_min: float=0.0              ,# - radius of the inner disk
    radius_max: float=1.0              ,# - radius of the outer disk
    arg_min   : float=-np.pi           ,# - left endian of arg
    arg_max   : float=np.pi            ,# - right endian of arg
    size      : int    =1              ,# - size of output list
    scale_real: float  =1.0            ,# - scale at real axis
    scale_imag: float  =1.0            ,# - scale at imag axis
    rotate    : float  =0.0            ,# - angle of rotation (/rad)
    center    : complex=0+0j           ,# - bias center of the domain
  )                                    :# Returns: None
    super().__init__(
      r_inner   =radius_min            ,
      r_outer   =radius_max            ,
      arg_min   =arg_min               ,
      arg_max   =arg_max               ,
      p         =2                     ,
      size      =size                  , 
      scale_real=scale_real            ,
      scale_imag=scale_imag            ,
      rotate    =rotate                , 
      center    =center                , 
    )
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _generate_coordinate(             # generate random coordinate
    self                               ,# Args: None
  ) -> list                            :# Returns: list of radius, angle
    r = np.sqrt(np.random.uniform(
      self.r_inner ** 2                , 
      self.r_outer ** 2                , 
      size=self.size                   ,
    ))
    a = np.random.uniform(
      self.arg_min                     , 
      self.arg_max                     , 
      size=self.size                   ,
    )
    return r, a
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _getpoints(                       # generate (|cos a|^p + |sin a|^p)^(-1/p)
    self                               ,# Args: 
    r                                  ,# - radius
    a                                  ,# - angle
  ) -> list                            :# Returns: list of coefficients (real)
    return r * np.exp(1j * a)
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def including(                        # judge if the point is included in domain
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: list of True, False
    z_inv = self._inverse_transform(z_origin)
    under_outer = (z_inv.real ** 2 + z_inv.imag ** 2 < self.r_outer ** 2)
    over_inner = (z_inv.real ** 2 + z_inv.imag ** 2 >= self.r_inner ** 2)
    angle = np.angle(z_inv)
    arg_fit = (angle >= self.arg_min) & (angle < self.arg_max)
    return under_outer & over_inner & arg_fit
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
""" ------------------------------------------------------------------------ """
""" Diamond Domain --------------------------------------------------------- """
""" ------------------------------------------------------------------------ """
# --------------------------------------#------------------------------------- #
class DiamondDomain(RandDomain):
  # ------------------------------------#------------------------------------- #
  def __init__(                         # initializer
    self                               ,# Args:
    semiax_min: float=0.0              ,# - semiaxis length of the inner elliptic
    semiax_max: float=1.0              ,# - semiaxis length of the outer elliptic
    arg_min   : float=-np.pi           ,# - left endian of arg
    arg_max   : float=np.pi            ,# - right endian of arg
    size      : int    =1              ,# - size of output list
    scale_real: float  =1.0            ,# - scale at real axis
    scale_imag: float  =1.0            ,# - scale at imag axis
    rotate    : float  =0.0            ,# - angle of rotation (/rad)
    center    : complex=0+0j           ,# - bias center of the domain
  )                                    :# Returns: None
    super().__init__(
      r_inner   =semiax_min            ,
      r_outer   =semiax_max            ,
      arg_min   =arg_min               ,
      arg_max   =arg_max               ,
      p         =1                     ,
      size      =size                  , 
      scale_real=scale_real            ,
      scale_imag=scale_imag            ,
      rotate    =rotate                , 
      center    =center                , 
    )
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _generate_coordinate(             # generate random coordinate
    self                               ,# Args: None
  ) -> list                            :# Returns: list of radius, angle
    r = np.random.uniform(
      self.r_inner                     , 
      self.r_outer                     , 
      size=self.size                   ,
    )
    a = np.random.uniform(
      self.arg_min                     , 
      self.arg_max                     , 
      size=self.size                   ,
    )
    return r, a
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def _getpoints(                       # generate (|cos a|^p + |sin a|^p)^(-1/p)
    self                               ,# Args: 
    r                                  ,# - radius
    a                                  ,# - angle
  ) -> list                            :# Returns: list of coefficients (real)
    return r * np.exp(1j * a) / (np.abs(np.cos(a)) + np.abs(np.sin(a)))
  # ------------------------------------#------------------------------------- #
  # ------------------------------------#------------------------------------- #
  def including(                        # judge if the point is included in domain
    self                               ,# Args:
    z_origin                           ,# - original z
  )                                    :# Returns: list of True, False
    z_inv = self._inverse_transform(z_origin)
    under_outer = (np.abs(z_inv.real) + np.abs(z_inv.imag) < self.r_outer)
    over_inner = (np.abs(z_inv.real) + np.abs(z_inv.imag) >= self.r_inner)
    angle = np.angle(z_inv)
    arg_fit = (angle >= self.arg_min) & (angle < self.arg_max)
    return under_outer & over_inner & arg_fit
  # ------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #