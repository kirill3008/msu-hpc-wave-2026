import math

def validate(row):
    n, dt, steps = row['n'], row['dt'], row['steps']
    lengths = [row['lx'], row['ly'], row['lz']]
    lam = sum(4 * ((n - 1) / l)**2 * math.sin(math.pi / (2 * (n - 1)))**2 for l in lengths)
    theta = 2 * math.asin(dt * math.sqrt(lam) / 2)
    omega = math.pi * math.sqrt(sum(1 / l**2 for l in lengths))
    peak = math.sin(math.pi * (n // 2) / (n - 1))**3
    errors = [peak * abs(math.cos(s * theta) - math.cos(omega * s * dt))
              for s in range(steps + 1)]
    assert abs(row['final_error'] - errors[-1]) < 2e-12, row
    assert abs(row['max_error'] - max(errors)) < 2e-12, row
    assert row['modal_error'] < 2e-12 and math.isfinite(row['modal_error']), row
    assert row['seconds'] > 0 and math.isfinite(row['seconds']), row

