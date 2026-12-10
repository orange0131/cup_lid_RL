"""Episode resets for embodiments whose devices this simulator serves."""


class SceneEpisodes:
    """Resets the configured world with each episode's seed.

    The embodiment stops before and waits for fresh device state after; this waits only for the simulator's
    clock to restart, so no pre-reset state is mistaken for the new episode.
    """

    capabilities = frozenset({"auto_reset", "resettable", "seedable"})

    def __init__(self, control):
        self.control = control

    def __call__(self, embodiment, scene, seed):
        if scene.setup:
            raise ValueError(
                "Select the world with --scene at simulator startup; this episode hook resets that world"
            )
        before = embodiment.clock.now_ns()
        if seed is not None:
            self.control.set_seed(seed)
        self.control.reset_and_wait(clock_before_ns=before)
