from glob import glob
from setuptools import find_packages, setup

package_name = "lia_simple_pose_estimation"

setup(
    name=package_name,
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="Simple mask/depth EstimateObjectPose action server for Lia.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "simple-pose-estimator = "
            "lia_simple_pose_estimation.simple_pose_estimator:main",
            "estimate-pose-from-segment = "
            "lia_simple_pose_estimation.estimate_pose_from_segment_client:main",
        ],
    },
)
