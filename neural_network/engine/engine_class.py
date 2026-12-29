"""Engine facade used by the tabs; delegates to the pure functions in this package."""
from engine import data, experiments, maps, train, validate


class Engine:
    """Thin object carrying the engine functions so tabs receive one argument."""

    make_dataset = staticmethod(data.make_dataset)
    new_run = staticmethod(train.TrainRun)
    train_chunk = staticmethod(train.train_chunk)
    best_epoch = staticmethod(train.best_epoch)
    grid_maps = staticmethod(maps.grid_maps)
    check_controls = staticmethod(validate.check_controls)
    overfit_scenario = staticmethod(experiments.overfit_scenario)
