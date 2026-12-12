'''
SB2-tyyliset learning rate -aikataulut SB3:n / SBX:n muodossa (funktio progress_remaining 1.0 -> 0.0).

Sama kuin sb3_contrib.acktr.acktr.make_sb2_lr_schedule, mutta ilman sb3_contribin (ja torchin) riippuvuutta,
jotta PPO-runnerit (SB3 ja SBX) toimivat myös ympäristössä, jossa sb3_contribia ei ole.
'''
from typing import Callable, Union

AIKATAULUT = {'constant', 'linear', 'double_linear_con', 'middle_drop', 'double_middle_drop'}


def make_sb2_lr_schedule(learning_rate: Union[float, Callable[[float], float]],
                         lr_schedule: str) -> Union[float, Callable[[float], float]]:
    '''SB2:n legacy Scheduler SB3:n progress_remaining-muodossa (1.0 -> 0.0).'''
    if callable(learning_rate):
        return learning_rate

    initial_lr = float(learning_rate)
    if initial_lr <= 0.0:
        raise ValueError('learning_rate must be positive.')
    name = lr_schedule.lower()
    if name not in AIKATAULUT:
        raise ValueError(f'Unknown lr_schedule={lr_schedule!r}. Supported: ' + ', '.join(sorted(AIKATAULUT)))

    def schedule(progress_remaining: float) -> float:
        remaining = float(progress_remaining)
        if name == 'constant':
            return initial_lr
        if name == 'linear':
            return initial_lr * remaining
        # SB2:n Scheduler saa kuluneen osuuden, SB3 antaa jäljellä olevan.
        elapsed = 1.0 - remaining
        if name == 'double_linear_con':
            return initial_lr * max(0.125, 1.0 - 2.0 * elapsed)
        if name == 'middle_drop':
            return initial_lr * (0.075 if remaining < 0.75 else remaining)
        # double_middle_drop
        if remaining < 0.25:
            return initial_lr * 0.125
        if remaining < 0.75:
            return initial_lr * 0.075
        return initial_lr * remaining

    return schedule
