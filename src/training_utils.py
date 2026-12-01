"""Gradient averaging only; clustering remains per physical microbatch."""
def average_accumulated_gradients(parameters, sample_count):
    if sample_count <= 0:
        raise ValueError('Accumulation window must contain samples')
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.div_(sample_count)
