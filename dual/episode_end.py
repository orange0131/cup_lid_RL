"""Close the task recording before reusing the accepted initial Home."""


def finish_recording_for_home(recording, startup_home):
    from deploy.fr3_sharpa_control.recording import rpc

    if not startup_home or startup_home.get("home_recovery") is not True:
        raise RuntimeError("Missing validated startup Home")
    if not recording.enabled or not recording.started:
        raise RuntimeError("Pedal Home requires an active recording")
    result = rpc(recording.path, "stop", timeout=2)
    if result.get("active") is not False:
        raise RuntimeError("Recording stop not confirmed; Home blocked")
    recording.path = None
    recording.started = False
    return dict(startup_home)
