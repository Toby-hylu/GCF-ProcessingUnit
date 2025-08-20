import Geconfrac as GCF
from Mathtest import ComplexRand as cr
from Mathtest import ComplexPlot as cp
import numpy as np
import scipy.special as sp
import mpmath as mp

randfunc = cr.DiskDomain( 
  radius_max=0.25,
  radius_min=0,
  size=256,
  center=10+0j,
)
input_list = randfunc()
rmin, rmax, imin, imax = randfunc.get_intervals()
print(f"real axis: [{rmin}, {rmax}], imag axis: [{imin, imax}]")

gcf = GCF.erf(np.exp, pq_scale=True)
true_list = gcf.baseline(input_list)
appr_list = gcf.approximate(input_list, max_iter=20)

errval = np.abs((true_list - appr_list) / true_list + 1e-7)

cp.ComplexHeatMap(
  input_list, 
  errval, 
  rmin, 
  rmax, 
  imin, 
  imax, 
  carving=randfunc.including
)