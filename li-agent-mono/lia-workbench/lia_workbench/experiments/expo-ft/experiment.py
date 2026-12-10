"""Expo-ft entry for the existing single-left-arm cap deployment."""


def experiment(config):
    from lia_workbench.experiments.pi05_single_franka import experiment as deploy

    return deploy(config)
