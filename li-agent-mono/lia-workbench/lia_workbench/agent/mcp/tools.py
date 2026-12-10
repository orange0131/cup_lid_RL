"""Robot operation parameters and discoverable effects."""

STRING = {"type": "string", "minLength": 1, "maxLength": 128}
SESSION = {"session_id": STRING}
REQUEST = {**SESSION, "request_key": STRING}
TARGETS = {
    "type": "object",
    "minProperties": 1,
    "maxProperties": 256,
    "additionalProperties": {"type": "number"},
}
GROUP = {"group": STRING}


def schema(properties=None, required=None):
    properties = properties or {}
    return dict(
        type="object",
        properties=properties,
        required=list(properties) if required is None else required,
        additionalProperties=False,
    )


TOOLS = {
    "robots_list": (
        "List allowed robotd instances and occupancy without acquiring control.",
        schema(),
    ),
    "robot_describe": (
        "Describe groups, device units/limits, cameras, model, preparation side effects and compute collision scope. Does not acquire control.",
        schema({"robot_id": STRING}),
    ),
    "control_open": (
        "Allocate an application control session with a server-monotonic lease. Does not reset or acquire control; inspect preparation effects before control_prepare.",
        schema({"robot_id": STRING}),
    ),
    "control_prepare": (
        "Explicitly reset and acquire robot control in an independent process. May connect devices and reset the scene as described. Durable request_key prevents replay; poll operation_status.",
        schema(REQUEST),
    ),
    "control_status": (
        "Read control preparation, measured stop evidence and remaining lease. Does not imply task success.",
        schema(SESSION),
    ),
    "control_renew": (
        "Renew this caller-owned control session using a normal MCP call before its lease expires. Expired sessions cannot be revived.",
        schema(SESSION),
    ),
    "control_close": (
        "Stop owned motion, release this session and finish recording. Old requests cannot reactivate it. Reports unconfirmed stops separately.",
        schema(SESSION),
    ),
    "robot_observe": (
        "Read latest joint and selected camera samples after explicit preparation. Device units and source clock/timestamps are retained; images are bounded PNG content. Samples are not asserted synchronous.",
        schema(
            {
                **SESSION,
                "cameras": {"type": "array", "items": STRING, "maxItems": 16},
                "max_image_bytes": {
                    "type": "integer",
                    "minimum": 1024,
                    "maximum": 2097152,
                },
                "max_image_edge": {"type": "integer", "minimum": 16, "maximum": 1024},
            },
            ["session_id"],
        ),
    ),
    "robot_move_joints": (
        "Submit a bounded named joint target in the device units from robot_describe. Name every joint in the selected group. Unselected joints hold measured start. Uses configured velocity/acceleration/deadline; poll measured feedback, not task success.",
        schema({**REQUEST, **GROUP, "targets": TARGETS}),
    ),
    "robot_stop": (
        "Preempt motion independently of computation and images; hold position while retaining the prepared control session. Returns actual stop evidence or unconfirmed state.",
        schema(SESSION),
    ),
    "operation_status": (
        "Query admitted operation: submitted, sequence_complete, feedback_reached and stop_confirmed are distinct. A returned operation ID is not completion. Does not renew a control lease.",
        schema({"operation_id": STRING}),
    ),
    "operation_cancel": (
        "Cancel only the indicated active operation and stop its robot. Completed or old operation IDs cannot cancel a later operation.",
        schema({"operation_id": STRING}),
    ),
    "robot_fk": (
        "Compute FK without motion in the selected URDF chain base. Optional positions must be complete named device state; otherwise uses current feedback. Returns model identity and collision scope.",
        schema({**SESSION, **GROUP, "positions": TARGETS}, ["session_id", "group"]),
    ),
    "robot_ik": (
        "Compute IK without motion from a 4x4 base-to-tip rigid transform (translation metres). Returns named targets in device units; no collision check for PyRoki.",
        schema(
            {
                **SESSION,
                **GROUP,
                "pose": {
                    "type": "array",
                    "minItems": 4,
                    "maxItems": 4,
                    "items": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                },
            }
        ),
    ),
    "robot_plan": (
        "Compute a bounded joint plan without motion from measured state, using device-unit named targets. Binds this session, model/mapping identity, start, limits and expiry; collision scope is explicit.",
        schema({**SESSION, **GROUP, "targets": TARGETS}),
    ),
    "robot_execute_plan": (
        "Explicitly execute a plan from this session only after checking actual start, model and expiry. Rejects mismatch; never silently replans. Poll operation_status for feedback.",
        schema({**REQUEST, "plan_id": STRING}),
    ),
    "recording_status": (
        "Query record producer health and durable completion separately from robot/task outcomes.",
        schema(),
    ),
    "recording_events": (
        "Read this caller’s Lia tool and robot events without experimental execution dependencies.",
        schema({"limit": {"type": "integer", "minimum": 1, "maximum": 200}}, []),
    ),
    "recording_artifacts": (
        "List controlled record artifact endpoints; availability and finalization are explicit.",
        schema(),
    ),
}
