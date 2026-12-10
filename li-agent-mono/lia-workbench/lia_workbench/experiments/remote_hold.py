"""Hold a configured robotd body at its measured joint positions."""


def experiment(config):
    from inspect_robots.policy import PolicyConfig, PolicyInfo
    from inspect_robots.scene import Scene
    from inspect_robots.types import Action, ActionChunk
    from lia_robots.core.paths import lia_home
    from lia_robots.robots.remote import connect
    from lia_workbench.integrations.inspect import episode

    class Hold:
        def __init__(self, body):
            self.info = PolicyInfo(
                "hold", body.info.action_space, body.info.observation_space
            )
            self.config = PolicyConfig()

        def reset(self, scene):
            pass

        def act(self, observation):
            return ActionChunk([Action(observation.state["joint_pos"].copy())])

    robot_id = config["robot_id"]
    endpoint = config.get("endpoint", "unix://" + str(lia_home() / "run/robotd.sock"))
    return episode(
        lambda: connect(endpoint, robot_id=robot_id),
        Hold,
        Scene("hold", config.get("instruction", "Hold measured position")),
        max_steps=config.get("steps", 200),
        seed=config.get("seed"),
    )
