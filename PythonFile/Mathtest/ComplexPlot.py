import matplotlib.pyplot as plt
from typing import List, Callable
import numpy as np
from scipy.interpolate import griddata
# --------------------------------------#------------------------------------- #
def ComplexHeatMap(                     # Args: 
  inputs      : List[complex]          ,# - complex inputs z
  outputs     : List[float]            ,# - w = f(z), a real number function
  real_min    : float                  ,# - minimum on real axis
  real_max    : float                  ,# - maximum on real axis
  imag_min    : float                  ,# - minimum on imag axis
  imag_max    : float                  ,# - maximum on imag axis
  carving     : Callable=None          ,# - carving function
  resolution_x: int=50                 ,# - resolution on real axis
  resolution_y: int=50                 ,# - resolution on imag axis
  title       : str=None               ,# - title of the figure
  x_label     : str=None               ,# - x label
  y_label     : str=None               ,# - y label
  output_label: str=None               ,# - label of output
  bar_label   : str=None               ,# - label of colorbar
)                                      :# Returns: None, a figure
  points = np.vstack([inputs.real, inputs.imag]).T

  real_buffer = 0.125 * (real_max - real_min)
  imag_buffer = 0.125 * (imag_max - imag_min)
  
  grid_x, grid_y = np.mgrid[
    real_min-real_buffer:real_max+real_buffer:complex(0, resolution_x), 
    imag_min-imag_buffer:imag_max+imag_buffer:complex(0, resolution_y)
  ]

  inter_grid = griddata(points, outputs, (grid_x, grid_y), method='cubic')

  if carving is not None: 
    allowed = carving(grid_x + 1j * grid_y)
    inter_grid[~allowed] = np.nan
  
  plt.figure(figsize=(6,6))
  plt.imshow(
    inter_grid.T                       ,
    extent=[
      real_min                         , 
      real_max                         , 
      imag_min                         , 
      imag_max
    ]                                  ,
    origin='lower'                     ,
    cmap  ='jet'
  )
  plt.colorbar(label=bar_label if bar_label is not None else 'Value Magnitude')
  plt.title(title if title is not None else 'Heat Map of Complex Input to Real Output')
  plt.xlabel(x_label if x_label is not None else 'Real Part')
  plt.ylabel(y_label if y_label is not None else 'Imaginary Part')
  
  # plt.legend()
  plt.show()
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def ComplexIterPlot(                    # Args: 
  inputs : List[complex]               ,# - iteration inputs
  title  : str=None                    ,# - title of figure
  x_label: str=None                    ,# - x label
  y_label: str=None                    ,# - y label
): 
  real_part = [i.real for i in inputs]
  imag_part = [i.imag for i in inputs]

  plt.xlim(min(real_part) * 0.875, max(real_part) * 1.125)
  plt.ylim(min(imag_part) * 0.875, max(imag_part) * 1.125)
  
  plt.figure(figsize=(6,6))
  plt.plot(
    real_part, 
    imag_part, 
    marker='o',
    linestyle='-', 
    color='b', 
  )
  plt.scatter(
    real_part[0],
    imag_part[0], 
    color='green',
    marker='s',
    s=100,
    label='Start'
  )
  plt.scatter(
    real_part[1],
    imag_part[1], 
    color='red',
    marker='x',
    s=150,
    label='Start2'
  )
  plt.scatter(
    real_part[-1],
    imag_part[-1], 
    color='red',
    marker='x',
    s=150,
    label='Target'
  )
  for i, (real, imag) in enumerate(zip(real_part, imag_part)): 
    plt.text(real+0.05, imag+0.05, f'Iter{i}', fontsize=15)
  plt.title(title if title is not None else 'Complex Iteration')
  plt.xlabel(x_label if x_label is not None else 'Real Part')
  plt.ylabel(y_label if y_label is not None else 'Imaginary Part')
  # plt.axhline(0, color='black', linewidth=0.5)
  # plt.axvline(0, color='black', linewidth=0.5)
  plt.legend()
  plt.show()
# --------------------------------------#------------------------------------- #