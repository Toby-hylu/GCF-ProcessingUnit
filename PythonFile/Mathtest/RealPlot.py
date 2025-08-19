import matplotlib.pyplot as plt
# --------------------------------------#------------------------------------- #
def RealIter(
  iterations,                           # Array of iterations
  values,                               # Array of values
  labels=None,                          # label array
  target_values=None,                   # the approximation target
  interval=None,                        # interval of convergence
  threshold=None,                       # threshold of convergence
  threshold_label=None,                 # label of threshold
  vertical_line=None,                   # vertical line of interval
  vertical_line_label=None,             # label of vertical line
  logscale=False,                       # apply log scale
  x_label='iteration',
  y_label='value',
  title='',
):
  plt.figure(figsize=(6,6))
  num_curves = len(values)

  for i in range(num_curves):
    value = values[i]
    label = labels[i] if labels is not None else None
    plt.plot(iterations, value, label=label)

    if target_values is not None:
      plt.axhline(y=target_values[i], color='r', linestyle='--')

  if logscale:
    plt.yscale('log')

  if interval is not None:
    plt.axhspan(interval[0], interval[1], alpha=0.8, color='gray')

  if threshold is not None:
    label = threshold_label if threshold_label is not None else 'threshold'
    plt.axhline(y=threshold, color='r', linestyle='--', label=label)

  if vertical_line is not None:
    label = vertical_line_label if vertical_line_label is not None else 'vertical line'
    plt.axvline(x=vertical_line, color='g', linestyle='--', label=label)

  plt.xlabel(x_label)
  plt.ylabel(y_label)
  plt.title(title)

  plt.xlabel(x_label)
  plt.ylabel(y_label)
  plt.title(title)
  if labels is not None:
    plt.legend()
  plt.show()
# --------------------------------------#------------------------------------- #
# --------------------------------------#------------------------------------- #
def RealScatter(
  inputs,                               # input array
  outputs,                              # output array
  labels=None,                          # label array
  threshold_list=None,                  # threshold array
  title='',
  x_label='input',
  y_label='output',
  logscale=False,
):
  plt.figure(figsize=(6,6))
  num_curves = len(outputs)

  for i in range(num_curves):
    output = outputs[i]
    label = labels[i] if labels is not None else None
    print(f"size of input: {np.shape(inputs)}")
    print(f"size of output: {np.shape(output)}")
    plt.scatter(inputs, output, label=label)

  if threshold_list is not None:
    for threshold in threshold_list:
      plt.axhline(y=threshold, color='r', linestyle='--')

  if logscale:
    plt.yscale('log')

  plt.xlabel(x_label)
  plt.ylabel(y_label)
  plt.title(title)
  if labels is not None:
    plt.legend()
  plt.show()
# --------------------------------------#------------------------------------- #